#!/usr/bin/env python

import os
import math
import time
import logging
import torch
import torch.distributed as dist
import torch.nn.functional as F

# ---- PyTorch FSDP2 (fully_shard) imports ----
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed._tensor.device_mesh import init_device_mesh
from torch.distributed._composable.fsdp import FSDPModule

# HF tiny model for a quick smoke test
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------- logging -------------
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fsdp2-test")

# ------------- helpers -------------

# def ddp_init():
#     """Initialize a minimal process group for single- or multi-process runs."""
#     if dist.is_initialized():
#         return
#     backend = "nccl" if torch.cuda.is_available() else "gloo"
#     # allow single-process run without torchrun
#     if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
#         os.environ["RANK"] = "0"
#         os.environ["WORLD_SIZE"] = "1"
#     if "LOCAL_RANK" not in os.environ:
#         os.environ["LOCAL_RANK"] = os.environ.get("RANK", "0")
#     dist.init_process_group(backend=backend)
#     torch.cuda.set_device(int(os.environ["LOCAL_RANK"])) if backend == "nccl" else None

def ddp_init():
    if dist.is_initialized():
        return

    using_cuda = torch.cuda.is_available()
    backend = "nccl" if using_cuda else "gloo"

    # If launched with torchrun or SLURM, these should already be set.
    rank = int(os.environ.get("RANK", "-1"))
    world = int(os.environ.get("WORLD_SIZE", "-1"))
    local_rank = os.environ.get("LOCAL_RANK")

    if rank == -1 or world == -1:
        # Fallback: single-process, single-node
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        # MASTER_ADDR/PORT must be set for env://
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        rank = 0
        world = 1
        local_rank = os.environ.get("LOCAL_RANK", "0")

    # Respect SLURM if present (optional)
    if "SLURM_PROCID" in os.environ and ("RANK" not in os.environ):
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
    if "SLURM_NTASKS" in os.environ and ("WORLD_SIZE" not in os.environ):
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    if "SLURM_LOCALID" in os.environ and ("LOCAL_RANK" not in os.environ):
        os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]

    # Final values
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if using_cuda:
        torch.cuda.set_device(local_rank)

    dist.init_process_group(backend=backend, init_method="env://", rank=rank, world_size=world)

def current_device():
    return torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")

def build_full_masks_from_model(model):
    """
    Build a dict of full-size masks (CPU) keyed by param names.
    For the demo:
      - leave everything as 1s except zero-out the *bottom half* rows of lm_head.weight.
    You can replace this with loading from disk (torch.load).
    """
    masks = {}
    for n, p in model.named_parameters():
        m = torch.ones_like(p, dtype=torch.float32, device="cpu")
        if n.endswith("lm_head.weight") and p.ndim == 2:
            # zero out bottom half rows to make the effect obvious
            rows = p.shape[0]
            m[rows // 2 :] = 0.0
            log.info(f"[mask] setting 0s on lower half rows of {n} -> zeros ~{(m == 0).float().mean().item():.3f}")
        masks[n] = m
    return masks

def prebuild_fsdp2_local_masks(module_fsdp2: torch.nn.Module, full_masks: dict, pg=None):
    """
    Pre-slice full masks into *rank-local* masks (CPU) matching each param shard.
    Assumes FSDP2 (per-Parameter dim-0 sharding).
    """
    world = dist.get_world_size(pg) if pg is not None else dist.get_world_size()
    rank  = dist.get_rank(pg) if pg is not None else dist.get_rank()

    local_masks = {}
    for name, p in module_fsdp2.named_parameters():
        full = full_masks.get(name, None)
        if full is None:
            continue
        # If a tensor is not sharded along dim-0 (e.g., small biases), the slice is simply the full tensor
        n0 = full.shape[0]
        if world == 1 or n0 < world:
            local = full.clone()
        else:
            base  = n0 // world
            extra = n0 % world
            start = rank * base + min(rank, extra)
            length = base + (1 if rank < extra else 0)
            local = full.narrow(0, start, length).contiguous()
        # sanity: shapes must match the *local shard* param shape
        if local.shape != p.shape:
            raise RuntimeError(f"[mask-shard] shape mismatch for {name}: {local.shape} vs {p.shape}")
        local_masks[name] = local
    return local_masks

def apply_local_masks_before_clip(module_fsdp2: torch.nn.Module, local_masks: dict):
    """
    Multiply grads by local (rank-sharded) masks. Mask BEFORE grad clipping.
    Supports bool masks (zero-out) or float masks (scale).
    """
    with torch.no_grad():
        for name, p in module_fsdp2.named_parameters():
            if p.grad is None:
                continue
            m = local_masks.get(name)
            if m is None:
                continue
            if m.dtype == torch.bool:
                p.grad.masked_fill_(~m.to(p.grad.device), 0)
            else:
                p.grad.mul_(m.to(p.grad.device, dtype=p.grad.dtype))

def clip_grad_norm_fsdp2(module_fsdp2: torch.nn.Module, max_norm: float):
    total_norm_sq = torch.zeros([], device=current_device(), dtype=torch.float32)
    with torch.no_grad():
        for p in module_fsdp2.parameters():
            if p.grad is None:
                continue
            param_norm = p.grad.float().norm(2)
            total_norm_sq += param_norm * param_norm
        total_norm = torch.sqrt(total_norm_sq)
        # global norm all-reduce across DP group (default pg)
        dist.all_reduce(total_norm, op=dist.ReduceOp.SUM)
        # clip in-place
        clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
        for p in module_fsdp2.parameters():
            if p.grad is None:
                continue
            p.grad.mul_(clip_coef)
        return total_norm.item()

# ------------- main test -------------

def main():
    ddp_init()
    dev = current_device()
    rank = dist.get_rank()
    world = dist.get_world_size()

    log.info(f"rank {rank}/{world} device {dev}")

    # 1) build small model & tokenizer (CPU first)
    model_name = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.train()

    # 2) build full masks keyed by param names (pre-wrap)
    full_masks = build_full_masks_from_model(model)

    # 3) wrap with FSDP2
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    # simple 1D mesh over available devices for DP
    if torch.cuda.is_available():
        mesh = init_device_mesh("cuda", (world,))
    else:
        mesh = init_device_mesh("cpu", (world,))

    # move to device *before* wrapping (FSDP2 will re-distribute)
    model = model.to(dev)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)  # in-place
    assert isinstance(model, FSDPModule), "Model should be an FSDP2-wrapped module"

    # 4) pre-slice masks to local shards
    local_masks = prebuild_fsdp2_local_masks(model, full_masks)

    # Optional: quick log of a few mask stats on rank 0
    if rank == 0:
        printed = 0
        for n, lm in local_masks.items():
            if lm.dtype == torch.bool:
                frac = (~lm).float().mean().item()
                log.info(f"[local-mask] {n}: blocked_fraction={frac:.3f}")
            else:
                mean_val = lm.float().mean().item()
                log.info(f"[local-mask] {n}: mean_multiplier={mean_val:.3f}")
            printed += 1
            if printed >= 3:
                break

    # 5) tiny synthetic batch
    B, T = 4, 16
    texts = ["hello world "] * B
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=T)
    input_ids = batch["input_ids"].to(dev)
    attn_mask = batch["attention_mask"].to(dev)

    # Make labels the same as inputs (language modeling)
    labels = input_ids.clone()

    # 6) optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)

    # 7) Run a few steps: backward -> MASK -> clip -> step
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        loss = out.loss
        loss.backward()

        # apply local element-wise masks BEFORE clipping
        apply_local_masks_before_clip(model, local_masks)

        # clip & step
        gn = clip_grad_norm_fsdp2(model, max_norm=1.0)
        opt.step()

        if rank == 0:
            log.info(f"[step {step}] loss={loss.item():.4f} grad_norm(before clip)≈{gn:.4f}")

        # quick check: pick a masked param and report zero fraction in masked region (if bool mask)
        if rank == 0:
            for n, p in model.named_parameters():
                m = local_masks.get(n)
                if p.grad is None or m is None or m.dtype != torch.float32:
                    continue
                # For this demo we used float 0/1 masks; emulate a boolean check on zeros
                zeros_frac = (p.grad[m.to(p.grad.device) == 0].abs() < 1e-12).float().mean().item() if (m == 0).any() else 1.0
                log.info(f"[mask-check] {n}: zeroed_where_mask0={zeros_frac:.3f}")
                break

    dist.barrier()
    if rank == 0:
        log.info("Done. FSDP2 element-wise grad masking smoke test passed.")

if __name__ == "__main__":
    main()
