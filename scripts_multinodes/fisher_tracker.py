# -*- coding: utf-8 -*-
"""
fisher_tracker_gated.py (robust)
Tracks exact K-FAC factors A = E[h h^T] and G = E[g g^T] for a single decoder block.
Gating ensures capture only when you explicitly enable it (e.g., inside VERL update_policy).
Uses a forward hook + output.register_hook to reliably capture g.
"""

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist

# ----------------------------- Gating flags -----------------------------
_CAPTURE_FLAG = contextvars.ContextVar("kfac_capture_enabled", default=False)
_TOKEN_MASK   = contextvars.ContextVar("kfac_token_mask", default=None)  # [N] or [B,T]

# --------------------------- Small utilities ----------------------------
def _is_dist():
    return dist.is_available() and dist.is_initialized()

def _allreduce_sum_(x: torch.Tensor, group=None):
    if _is_dist():
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    return x

@contextmanager
def _no_grad():
    prev = torch.is_grad_enabled()
    try:
        torch.set_grad_enabled(False)
        yield
    finally:
        torch.set_grad_enabled(prev)

# --------------------------- Tracker definition -------------------------
@dataclass
class TrackSpec:
    name: str
    module: nn.Module
    shard: str = "none"  # "none" | "row" | "col"

class OneBlockKfacCovTracker:
    """
    Exact per-step A = E[h h^T] and G = E[g g^T] for chosen Linear modules.
    Robust via forward hook + Tensor.register_hook on the module output.
    """

    def __init__(
        self,
        specs: List[TrackSpec],
        dp_group=None,
        mp_group=None,
        dtype: torch.dtype = torch.float32,
        store_on_cpu: bool = True,
        ema_beta: Optional[float] = None,  # None => per-step snapshot; e.g., 0.98 to smooth
        debug: bool = False,
    ):
        self.specs = specs
        self.dp_group = dp_group
        self.mp_group = mp_group
        self.dtype = dtype
        self.store_on_cpu = store_on_cpu
        self.ema_beta = ema_beta
        self.debug = debug

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._state: Dict[str, Dict] = {}
        self.history: Dict[str, List[Dict]] = {}

        for sp in self.specs:
            self._state[sp.name] = {
                "h_stack": [],   # list of tuples (h:[N,d_in] float32, mask:[N] or None)
                "HtH": None,     # [d_in, d_in]
                "GtG": None,     # [d_out, d_out]
                "N_h": 0.0,      # effective token weight used for A
                "N_g": 0,        # token count seen for G
                "A_ema": None,
                "G_ema": None,
                "fwd_count": 0,
                "bwd_count": 0,
            }
            self.history[sp.name] = []

    # ---------------------- public API: gating ----------------------
    @contextmanager
    def capture(self, token_mask: Optional[torch.Tensor] = None):
        t1 = _CAPTURE_FLAG.set(True)
        t2 = _TOKEN_MASK.set(token_mask)
        try:
            yield
        finally:
            _TOKEN_MASK.reset(t2)
            _CAPTURE_FLAG.reset(t1)

    @contextmanager
    def suppress(self):
        t = _CAPTURE_FLAG.set(False)
        try:
            yield
        finally:
            _CAPTURE_FLAG.reset(t)

    # ---------------------- attach / detach ------------------------
    def attach(self):
        for sp in self.specs:
            self._handles.append(sp.module.register_forward_hook(self._make_fwd(sp)))

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ------------------------- hooks (core) ------------------------
    def _make_fwd(self, sp: TrackSpec):
        """
        Forward hook that:
          1) saves h (flattened) + mask (flattened)
          2) registers a grad hook on the module's output to accumulate G and pair with h for A
        """
        def fwd(mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor):
            if not _CAPTURE_FLAG.get():
                return
            # skip forwards under no_grad()
            if not torch.is_grad_enabled():
                return

            x = inputs[0]
            if not torch.is_tensor(x):
                return
            y = output
            if not torch.is_tensor(y) or (y.grad_fn is None):
                # no backward will traverse this output
                return

            with _no_grad():
                # Save h and (optional) mask
                h = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float32)
                m = _TOKEN_MASK.get()
                if m is not None:
                    if m.dim() == 2:
                        m = m.reshape(-1)
                    m = m.to(device=h.device, dtype=h.dtype)
                st = self._state[sp.name]
                st["h_stack"].append((h, m))
                st["fwd_count"] += 1

            # Register a grad hook on the module output to capture g later
            def _on_grad(dy: torch.Tensor):
                # Note: backward may run outside the with-block's lexical scope,
                # but we don't need gating here—this fires only for this forward's graph.
                if not torch.is_tensor(dy):
                    return
                with _no_grad():
                    g = dy.detach().reshape(-1, dy.shape[-1]).to(dtype=torch.float32)

                    # Pair with matching h
                    st = self._state[sp.name]
                    if len(st["h_stack"]) == 0:
                        return  # stray backward; ignore safely
                    h_local, m_local = st["h_stack"].pop()

                    # lazy alloc
                    if st["HtH"] is None:
                        st["HtH"] = torch.zeros(h_local.shape[1], h_local.shape[1],
                                                dtype=self.dtype, device=h_local.device)
                    if st["GtG"] is None:
                        st["GtG"] = torch.zeros(g.shape[1], g.shape[1],
                                                dtype=self.dtype, device=g.device)

                    # A update: H^T (diag(m)) H  or  H^T H if no mask
                    if m_local is not None:
                        st["HtH"] += (h_local * m_local.unsqueeze(1)).T @ h_local
                        st["N_h"]  += float(m_local.sum().item())
                    else:
                        st["HtH"] += h_local.T @ h_local
                        st["N_h"]  += h_local.shape[0]

                    # G update: G^T G
                    st["GtG"] += g.T @ g
                    st["N_g"]  += g.shape[0]
                    st["bwd_count"] += 1

            # Important: register the hook on the Tensor 'y'
            y.register_hook(_on_grad)

        return fwd

    # ------------------------ reduction & readout -------------------
    def finish_step(self, global_step: int) -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}

        for sp in self.specs:
            name = sp.name
            st = self._state[name]
            HtH, GtG = st["HtH"], st["GtG"]
            N_h, N_g = st["N_h"], st["N_g"]

            if self.debug:
                print(f"[dbg] {name}: fwd={st['fwd_count']} bwd={st['bwd_count']} "
                      f"N_h={N_h} N_g={N_g} HtH?{HtH is not None} GtG?{GtG is not None}")

            # Nothing captured this step
            if (HtH is None) or (GtG is None) or (N_h == 0) or (N_g == 0):
                out[name] = {"step": int(global_step), "A": None, "G": None, "N_h": 0.0, "N_g": 0}
                # hard reset
                st["h_stack"].clear()
                st["HtH"], st["GtG"], st["N_h"], st["N_g"] = None, None, 0.0, 0
                st["fwd_count"], st["bwd_count"] = 0, 0
                continue

            # DP reductions (sum)
            _allreduce_sum_(HtH, self.dp_group)
            _allreduce_sum_(GtG, self.dp_group)
            Nh_t = torch.tensor([N_h], device=HtH.device, dtype=HtH.dtype)
            Ng_t = torch.tensor([N_g], device=GtG.device, dtype=GtG.dtype)
            _allreduce_sum_(Nh_t, self.dp_group)
            _allreduce_sum_(Ng_t, self.dp_group)
            N_h_glob = float(Nh_t.item())
            N_g_glob = int(Ng_t.item())

            # TP reductions only for sharded factor
            if sp.shard == "row":
                _allreduce_sum_(HtH, self.mp_group)
            if sp.shard == "col":
                _allreduce_sum_(GtG, self.mp_group)

            # normalize
            A_step = HtH / max(N_h_glob, 1.0)
            G_step = GtG / max(N_g_glob, 1)

            # EMA (optional)
            if self.ema_beta is not None:
                beta = self.ema_beta
                st["A_ema"] = A_step.clone() if st["A_ema"] is None else st["A_ema"].mul(beta).add(A_step, alpha=1 - beta)
                st["G_ema"] = G_step.clone() if st["G_ema"] is None else st["G_ema"].mul(beta).add(G_step, alpha=1 - beta)
                A_out, G_out = st["A_ema"], st["G_ema"]
            else:
                A_out, G_out = A_step, G_step

            if self.store_on_cpu:
                A_out = A_out.detach().cpu()
                G_out = G_out.detach().cpu()

            out[name] = {
                "step": int(global_step),
                "A": A_out,
                "G": G_out,
                "N_h": N_h_glob,
                "N_g": N_g_glob,
            }

            # reset step accumulators (keep EMA)
            st["h_stack"].clear()
            st["HtH"], st["GtG"], st["N_h"], st["N_g"] = None, None, 0.0, 0
            st["fwd_count"], st["bwd_count"] = 0, 0

        return out

# ----------------------- Helpers for HF models ---------------------
def build_hf_block_specs(block: nn.Module) -> List[TrackSpec]:
    specs: List[TrackSpec] = []
    attn = getattr(block, "self_attn", None) or getattr(block, "attention", None) or getattr(block, "attn", None)
    if attn is not None:
        if hasattr(attn, "q_proj"):
            specs += [
                TrackSpec("q_proj", attn.q_proj, "none"),
                TrackSpec("k_proj", attn.k_proj, "none"),
                TrackSpec("v_proj", attn.v_proj, "none"),
                TrackSpec("o_proj", attn.o_proj, "none"),
            ]
        elif hasattr(attn, "query_key_value"):
            specs += [TrackSpec("qkv_fused", attn.query_key_value, "none")]
            if hasattr(attn, "dense"):
                specs += [TrackSpec("o_proj", attn.dense, "none")]
    mlp = getattr(block, "mlp", None) or getattr(block, "feed_forward", None)
    if mlp is not None:
        for nm in ("up_proj", "gate_proj", "down_proj", "fc_in", "fc_out"):
            if hasattr(mlp, nm):
                specs.append(TrackSpec(f"mlp_{nm}", getattr(mlp, nm), "none"))
    return specs

# ---------------------- VERL integration (optional) ----------------------
def patch_verl_compute_log_prob_suppress(tracker: OneBlockKfacCovTracker):
    try:
        from verl.workers.actor.dp_actor import DataParallelPPOActor
        orig = DataParallelPPOActor.compute_log_prob
        def _wrapped(self, *args, **kwargs):
            with tracker.suppress():
                return orig(self, *args, **kwargs)
        DataParallelPPOActor.compute_log_prob = _wrapped
        print("[tracker] VERL: patched DataParallelPPOActor.compute_log_prob with suppress().")
    except Exception as e:
        print(f"[tracker] VERL patch skipped (dp_actor not found): {e}")
    try:
        from verl.workers.actor.actor import Actor
        if hasattr(Actor, "compute_log_prob"):
            orig2 = Actor.compute_log_prob
            def _wrapped2(self, *args, **kwargs):
                with tracker.suppress():
                    return orig2(self, *args, **kwargs)
            Actor.compute_log_prob = _wrapped2
            print("[tracker] VERL: patched Actor.compute_log_prob with suppress().")
    except Exception:
        pass

def gate_update_policy_method(obj_with_update_policy, tracker: OneBlockKfacCovTracker):
    if not hasattr(obj_with_update_policy, "update_policy"):
        raise AttributeError("Object does not have update_policy()")
    orig = obj_with_update_policy.update_policy
    def _wrapped_update_policy(*args, **kwargs):
        mask = kwargs.pop("_kfac_token_mask", None)
        with tracker.capture(token_mask=mask):
            return orig(*args, **kwargs)
    obj_with_update_policy.update_policy = _wrapped_update_policy
    print("[tracker] Wrapped update_policy() with tracker.capture().")

# --------------------------- Demo / self-test ---------------------------
if __name__ == "__main__":
    from transformers import AutoModelForCausalLM
    # model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device); model.train()

    block = model.model.layers[0]
    specs = build_hf_block_specs(block)

    tracker = OneBlockKfacCovTracker(specs, dp_group=None, mp_group=None, store_on_cpu=True, ema_beta=None, debug=True)
    tracker.attach()

    B, T = 2, 64
    vocab = model.get_input_embeddings().weight.size(0)
    input_ids = torch.randint(0, vocab, (B, T), device=device, dtype=torch.long)
    attention_mask = torch.ones((B, T), device=device, dtype=torch.long)
    labels = input_ids.clone()

    with tracker.capture(token_mask=attention_mask):
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out.loss
        loss.backward()

    covs = tracker.finish_step(global_step=0)

    print("Fisher factors after one step:")
    for name, rec in covs.items():
        print("Module:", name)
        if rec["A"] is None:
            print("  (no data)")
            continue
        A, G = rec["A"], rec["G"]
        print(f"  tr(A)={float(A.trace()):.3e}, tr(G)={float(G.trace()):.3e}, N_h={rec['N_h']}, N_g={rec['N_g']}")
