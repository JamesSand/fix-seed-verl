#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, sys, argparse, warnings, logging, copy
import torch
import torch.nn as nn
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ---- VERL utils ----
from verl.utils.fsdp_utils import (
    get_init_weight_context_manager,
    get_fsdp_wrap_policy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    FSDPModule,
    fsdp_version,
    MixedPrecisionPolicy,
    CPUOffloadPolicy,
)

# -------- logging (force to stdout, unbuffered) --------
os.environ.setdefault("PYTHONUNBUFFERED", "1")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("qwen-fsdp2-deepcopy-mask")

def p(msg):
    print(msg, flush=True)

# ---------------- DDP init ----------------
def ddp_init():
    if dist.is_initialized():
        return
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"

    # torchrun / SLURM fallbacks
    os.environ.setdefault("RANK", os.environ.get("SLURM_PROCID", "0"))
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", os.environ["RANK"]))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    if use_cuda:
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)  # has .index
    else:
        dev = torch.device("cpu")

    # Try with device_id as a torch.device; fall back if unsupported
    try:
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=rank,
            world_size=world,
            device_id=dev,                 # <-- not an int anymore
        )
    except Exception:
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=rank,
            world_size=world,
        )

    print(f"[init] rank {rank}/{world} device {dev}", flush=True)

def dev():
    return torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")

# -------------------- mask helpers --------------------
def build_full_masks(actor: nn.Module, maybe_path: str, demo_zero_lower_half=True):
    """
    Load full (unsharded) masks from disk or build a demo mask.
    Returns dict[name] -> CPU tensor (float/bool).
    """
    full = {}
    if maybe_path and os.path.isfile(maybe_path):
        full = torch.load(maybe_path, map_location="cpu")
        log.info(f"Loaded FULL masks from {maybe_path} (keys={len(full)})")

    for name, p in actor.named_parameters():
        if name in full:
            continue
        m = torch.ones_like(p, dtype=torch.float32, device="cpu")
        if demo_zero_lower_half and p.ndim >= 1 and p.shape[0] > 0:
            m[p.shape[0] // 2 :] = 0.0
        full[name] = m

    log.info(f"Prepared FULL masks (keys={len(full)})")
    return full

def _build_mask_full_state_from_actor(actor, full_masks: dict):
    """
    Build rank-0 CPU state_dict of masks with dtype matching actor params.
    Other ranks return {}. Shapes must match.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank != 0:
        return {}

    state = {}
    for name, p_act in actor.named_parameters():
        m = full_masks.get(name)
        if m is None:
            m = torch.ones_like(p_act, dtype=torch.float32, device="cpu")
        if m.dtype == torch.bool:
            m = m.to(dtype=torch.float32)
        if tuple(m.shape) != tuple(p_act.shape):
            raise RuntimeError(f"Mask shape mismatch for {name}: {tuple(m.shape)} vs {tuple(p_act.shape)}")
        state[name] = m.to(device="cpu", dtype=p_act.dtype, copy=False)
    return state

def build_aux_mask_model_fsdp2(actor, full_masks, fsdp_kwargs, fsdp_config, mesh):
    """
    Create an aux 'mask model' that holds your masks as parameters,
    sharded identically to `actor` under FSDP2. Safe for meta tensors.
    """
    # Structural clone; on non-rank0 params may be meta -> that's fine
    mask_model = copy.deepcopy(actor)

    # Wrap with same FSDP2 config/mesh as actor
    apply_fsdp2(mask_model, fsdp_kwargs, fsdp_config)

    # Rank-0 builds CPU full mask state; fsdp2_load will broadcast and shard
    mask_full_state = _build_mask_full_state_from_actor(actor, full_masks)

    fsdp2_load_full_state_dict(mask_model, mask_full_state, mesh, cpu_offload=None)

    # Freeze
    for _, p in mask_model.named_parameters():
        p.requires_grad_(False)

    assert fsdp_version(mask_model) == 2 and isinstance(mask_model, FSDPModule)
    return mask_model

@torch.no_grad()
def apply_masks_from_aux(actor_module: nn.Module, aux_mask_params: dict):
    """
    Multiply actor grads by the corresponding mask param (DTensor×DTensor under FSDP2).
    """
    for name, p in actor_module.named_parameters():
        if p.grad is None:
            continue
        m = aux_mask_params.get(name)
        if m is None:
            continue
        # Cast mask to grad dtype (grad may be fp32 even if params are bf16)
        p.grad.mul_(m.to(dtype=p.grad.dtype))


# ------------- robust global grad-norm for FSDP2 -------------
@torch.no_grad()
def _replication_factor(dtensor_obj) -> int:
    try:
        shape = tuple(dtensor_obj.device_mesh.mesh.size())
    except Exception:
        return dist.get_world_size() if dist.is_initialized() else 1
    try:
        from torch.distributed.tensor import Replicate
    except Exception:
        from torch.distributed._tensor.api import Replicate  # type: ignore
    rf = 1
    for dim_size, pl in zip(shape, dtensor_obj.placements):
        try:
            if isinstance(pl, Replicate):
                rf *= int(dim_size)
        except Exception:
            pass
    return rf

@torch.no_grad()
def fsdp2_clip_grad_norm_robust(parameters, max_norm: float, norm_type: float = 2.0, foreach=None, group=None):
    import math
    from torch.nn.utils.clip_grad import _clip_grads_with_norm_
    params = list(parameters)
    grads, kept, seen = [], [], set()
    for p in params:
        if p.grad is None: continue
        pid = p.data_ptr()
        if pid in seen: continue
        seen.add(pid); grads.append(p.grad); kept.append(p)
    if not grads:
        dev_ = params[0].device if params else "cpu"
        return torch.tensor(0.0, device=dev_)
    device = grads[0].device
    if math.isinf(norm_type):
        local_max = torch.stack([g.detach().abs().max().to(torch.float32) for g in grads]).max()
        if dist.is_initialized(): dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=group)
        total_norm = local_max
    else:
        local_sq = torch.zeros((), device=device, dtype=torch.float32)
        for g in grads:
            v = g.detach().float().norm(2).pow(2)
            if hasattr(g, "placements") and hasattr(g, "device_mesh"):
                rf = _replication_factor(g)
                if rf > 1: v = v / rf
            local_sq += v
        if dist.is_initialized(): dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=group)
        total_norm = local_sq.sqrt()
    _clip_grads_with_norm_(kept, max_norm, total_norm, foreach)
    return total_norm

@torch.no_grad()
def apply_masks_from_aux(actor_module: nn.Module, aux_mask_params: dict):
    """
    Multiply actor grads by the corresponding mask param (DTensor×DTensor under FSDP2).
    """
    for name, p in actor_module.named_parameters():
        if p.grad is None:
            continue
        m = aux_mask_params.get(name)
        if m is None:
            continue
        # Cast mask to grad dtype (grad may be fp32 even if params are bf16)
        p.grad.mul_(m.to(dtype=p.grad.dtype))

# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen2.5-Math-7B")
    ap.add_argument("--mask-path", default="", help="Path to FULL (unsharded) mask dict .pt (name->tensor). If empty, a demo mask is built.")
    ap.add_argument("--fa2", action="store_true", help="Use FlashAttention2 with bf16+autocast.")
    ap.add_argument("--wrap-class", default="Qwen2DecoderLayer")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--reshard-after-forward", action="store_true", default=True)
    ap.add_argument("--no-reshard-after-forward", dest="reshard_after_forward", action="store_false")
    ap.add_argument("--gc", action="store_true")
    ap.add_argument("--mesh", choices=["1d","2d"], default="1d")
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--fsdp", type=int, default=0)
    args = ap.parse_args()

    ddp_init()
    rank, world = dist.get_rank(), dist.get_world_size()
    device = dev()
    log.info(f"rank {rank}/{world} device {device}")

    # --- tokenizer & config ---
    trust_remote_code = True
    p("[stage] loading tokenizer"); sys.stdout.flush()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    p("[stage] building config"); sys.stdout.flush()
    try:
        actor_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=trust_remote_code, attn_implementation=("flash_attention_2"))
    except Exception:
        actor_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=trust_remote_code)
        if not args.fa2: setattr(actor_cfg, "attn_implementation", "sdpa")
    for k, v in {"bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id}.items():
        if v is not None: setattr(actor_cfg, k, v)

    # --- build unsharded actor ---
    p("[stage] loading actor"); sys.stdout.flush()
    init_ctx = get_init_weight_context_manager(use_meta_tensor=not getattr(actor_cfg, "tie_word_embeddings", False), mesh=None)
    with init_ctx(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dtype = torch.bfloat16 if (args.fa2 and torch.cuda.is_available()) else torch.float32
        actor = AutoModelForCausalLM.from_pretrained(args.model, config=actor_cfg, trust_remote_code=trust_remote_code, torch_dtype=dtype)
        if args.gc:
            actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # ensure on device for FA2 case
        # if torch.cuda.is_available(): actor = actor.to("cuda")
    dist.barrier()
    if rank == 0: log.info("actor loaded")

    # # --- load/build FULL masks (all params) ---
    # p("[stage] building/loading masks"); sys.stdout.flush()
    # full_masks = {}
    # if args.mask_path and os.path.isfile(args.mask_path):
    #     full_masks = torch.load(args.mask_path, map_location="cpu")
    #     if rank == 0: log.info(f"Loaded FULL masks from {args.mask_path} (keys={len(full_masks)})")
    # # fill missing with ones or build demo
    # for name, p_ in actor.named_parameters():
    #     if name not in full_masks:
    #         m = torch.ones_like(p_, dtype=torch.float32, device="cpu")
    #         # demo: zero lower half rows if 1st dim exists
    #         if p_.ndim >= 1 and p_.shape[0] > 0:
    #             m[p_.shape[0]//2:] = 0.0
    #         full_masks[name] = m
    # if rank == 0: log.info(f"full_masks prepared (keys={len(full_masks)})")

    # # --- deepcopy model and replace weights with masks ---
    # p("[stage] deepcopy mask model"); sys.stdout.flush()
    # mask_model = copy.deepcopy(actor)  # share structure
    # with torch.no_grad():
    #     for name, p_ in mask_model.named_parameters():
    #         p(f"check {name} {p_.dtype} {p_.device}")
    #         m = full_masks[name]
    #         p_.detach_(); p_.requires_grad_(False); p_.data = m.clone().to(dtype=torch.float32)

    # --- FSDP2 config & mesh ---
    fsdp_config = {
        # "wrap_policy": {"transformer_layer_cls_to_wrap": args.wrap_class},
        "reshard_after_forward": args.reshard_after_forward,
        "offload_policy": False,
        "mixed_precision": {
            "param_dtype": "bf16" if (args.fa2 and torch.cuda.is_available()) else "fp32",
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
        },
    }
    auto_wrap_policy = get_fsdp_wrap_policy(module=actor, config=fsdp_config.get("wrap_policy", None), is_lora=False)
    if rank == 0: log.info(f"wrap_policy: {auto_wrap_policy}")

    from torch.distributed._tensor.device_mesh import init_device_mesh
    if args.mesh == "1d":
        mesh = init_device_mesh("cuda" if torch.cuda.is_available() else "cpu", (world,), mesh_dim_names=["fsdp"])
    else:
        dp = args.dp
        fs = args.fsdp if args.fsdp > 0 else (world // max(1, dp))
        assert dp * fs == world, f"dp * fsdp must equal world_size={world}; got {dp} * {fs}"
        mesh = init_device_mesh("cuda" if torch.cuda.is_available() else "cpu", (dp, fs), mesh_dim_names=["dp","fsdp"])

    mp_policy = MixedPrecisionPolicy(
        param_dtype=(torch.bfloat16 if (args.fa2 and torch.cuda.is_available()) else torch.float32),
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    cpu_offload = CPUOffloadPolicy(pin_memory=True) if fsdp_config["offload_policy"] else None
    fsdp_kwargs = dict(mesh=mesh, mp_policy=mp_policy, offload_policy=cpu_offload, reshard_after_forward=fsdp_config["reshard_after_forward"])

    # --- wrap & load ---
    p("[stage] wrap actor -> FSDP2"); sys.stdout.flush()
    actor_full_state = actor.state_dict()
    apply_fsdp2(actor, fsdp_kwargs, fsdp_config)
    fsdp2_load_full_state_dict(actor, actor_full_state, mesh, cpu_offload)
    assert fsdp_version(actor) == 2 and isinstance(actor, FSDPModule)
    
    # mask_model = build_aux_mask_model_fsdp2(actor, full_masks, fsdp_kwargs, fsdp_config, mesh)

    # Build/load FULL masks (CPU) and build aux mask model
    p("[stage] build/load FULL masks")
    full_masks = build_full_masks(actor, args.mask_path, demo_zero_lower_half=True)

    p("[stage] build aux mask model (FSDP2)")
    mask_model = build_aux_mask_model_fsdp2(actor, full_masks, fsdp_kwargs, fsdp_config, mesh)
    # Cache aux params once (name->param DTensor)
    aux_params = dict(mask_model.named_parameters())

    # p("[stage] wrap mask_model -> FSDP2"); sys.stdout.flush()
    # mask_full_state = mask_model.state_dict()  # contains CPU masks
    # apply_fsdp2(mask_model, fsdp_kwargs, fsdp_config)
    # fsdp2_load_full_state_dict(mask_model, mask_full_state, mesh, cpu_offload=None)
    # assert fsdp_version(mask_model) == 2 and isinstance(mask_model, FSDPModule)

    if rank == 0: log.info("FSDP2 wrapping complete")

    # --- tiny batch ---
    device_ = dev()
    B, T = 2, args.seq_len
    texts = ["你好，世界！", "Hello Qwen!"]
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=T)
    inputs = {k: v.to(device_) for k, v in batch.items()}
    labels = inputs["input_ids"].clone()

    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr)

    device = next(actor.parameters()).device

    def sync_probe(tag, device):
        if not dist.is_initialized():
            return
        t = torch.ones((), device=device)
        dist.all_reduce(t)  # everyone must hit this
        print(f"[rank {dist.get_rank()}] passed {tag}", flush=True)

    for step in range(args.steps):
        sync_probe(f"step{step}-start", device)

        opt.zero_grad(set_to_none=True)
        sync_probe(f"step{step}-zerograd", device)

        if args.fa2 and torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = actor(**inputs, labels=labels)
        else:
            out = actor(**inputs, labels=labels)
        sync_probe(f"step{step}-forward", device)

        loss = out.loss
        loss.backward()
        sync_probe(f"step{step}-backward", device)
        apply_masks_from_aux(actor, aux_params)
        # apply_deepcopy_masks_before_clip(actor, mask_model)
        
        sync_probe(f"step{step}-mask", device)

        params_for_clip = (p for p in actor.parameters() if p.grad is not None)
        gn = fsdp2_clip_grad_norm_robust(params_for_clip, max_norm=1.0, group=None)
        sync_probe(f"step{step}-clip", device)

        if torch.isfinite(gn):
            opt.step()
        else:
            log.warning(f"non-finite grad norm {float(gn)}; zeroing")
            opt.zero_grad()
        sync_probe(f"step{step}-optstep", device)

        if dist.get_rank() == 0:
            log.info(f"[step {step}] loss={loss.item():.4f} grad_norm≈{float(gn):.4f}")

    # ⚠️ For debugging: comment this out for now
    # dist.barrier()
    # if dist.get_rank() == 0: log.info("Done ✅")
    # dist.destroy_process_group()

    # --- training loop ---
    # for step in range(args.steps):
    #     opt.zero_grad(set_to_none=True)
    #     if args.fa2 and torch.cuda.is_available():
    #         with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    #             out = actor(**inputs, labels=labels)
    #     else:
    #         out = actor(**inputs, labels=labels)
    #     loss = out.loss
    #     loss.backward()

    #     apply_deepcopy_masks_before_clip(actor, mask_model)
    #     params_for_clip = (p for p in actor.parameters() if p.grad is not None)
    #     gn = fsdp2_clip_grad_norm_robust(params_for_clip, max_norm=1.0, group=None)

    #     if torch.isfinite(gn):
    #         opt.step()
    #     else:
    #         log.warning(f"non-finite grad norm {float(gn)}; zeroing")
    #         opt.zero_grad()

    #     if rank == 0:
    #         log.info(f"[step {step}] loss={loss.item():.4f} grad_norm≈{float(gn):.4f}")
    #     # dist.barrier()

    # graceful shutdown
    # dist.barrier()
    # if rank == 0: log.info("Done ✅")
    # dist.destroy_process_group()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # make sure exceptions surface per-rank
        import traceback
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        p(f"[FATAL][rank {os.environ.get('RANK','?')}] {e}\n{tb}")
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            raise
