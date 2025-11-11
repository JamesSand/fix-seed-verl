#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full SVD compare of a specific weight matrix between two HF models,
plus principal angles between top-r left/right singular subspaces.
All plots are saved to disk (no plt.show()).

Example:
python svd_compare.py \
  --base allenai/Llama-3.1-Tulu-3-8B-SFT \
  --after allenai/Llama-3.1-Tulu-3-8B-DPO \
  --layer 15 --part q_proj \
  --r 64 --outdir ./svd_out --prefix layer15_q
"""

import json
import argparse
from typing import Tuple, List, Optional
import os
import sys
from datetime import datetime

import numpy as np
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open

import matplotlib
matplotlib.use("Agg")  # ensure no GUI backend
import matplotlib.pyplot as plt


# ---------- Logging utility ----------
class TeeLogger:
    """
    A simple logger that writes to both stdout and a log file.
    """
    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log = open(log_path, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Ensure immediate write to file
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


# ---------- HF weight locating ----------
def resolve_weight_key(repo_id: str, key_hint: str) -> Tuple[str, str]:
    files = list_repo_files(repo_id)
    index_json_name = "model.safetensors.index.json"
    single_file_name = "model.safetensors"

    if index_json_name in files:
        index_path = hf_hub_download(repo_id=repo_id, filename=index_json_name)
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})

        if key_hint in weight_map:
            return key_hint, weight_map[key_hint]

        candidates = [k for k in weight_map if k.endswith(key_hint)]
        if len(candidates) == 1:
            k = candidates[0]
            return k, weight_map[k]
        if len(candidates) > 1:
            candidates.sort(key=len, reverse=True)
            k = candidates[0]
            return k, weight_map[k]

        tokens = key_hint.split(".")[-2:]
        candidates = [k for k in weight_map if all(t in k for t in tokens)]
        if candidates:
            candidates.sort(key=len, reverse=True)
            k = candidates[0]
            return k, weight_map[k]

        raise KeyError(f"[{repo_id}] Cannot locate key '{key_hint}'.")
    # single-file .safetensors
    if single_file_name in files:
        sf_path = hf_hub_download(repo_id=repo_id, filename=single_file_name)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            if key_hint in f.keys():
                return key_hint, single_file_name
            candidates = [k for k in f.keys() if k.endswith(key_hint)]
            if candidates:
                candidates.sort(key=len, reverse=True)
                return candidates[0], single_file_name

        raise KeyError(f"[{repo_id}] Cannot locate key '{key_hint}' in single-file model.")

    more = [p for p in files if p.endswith(".safetensors")]
    for fn in more:
        sf_path = hf_hub_download(repo_id=repo_id, filename=fn)
        try:
            with safe_open(sf_path, framework="pt", device="cpu") as f:
                if key_hint in f.keys():
                    return key_hint, fn
                candidates = [k for k in f.keys() if k.endswith(key_hint)]
                if candidates:
                    candidates.sort(key=len, reverse=True)
                    return candidates[0], fn
        except Exception:
            continue

    raise FileNotFoundError(f"[{repo_id}] Could not find key '{key_hint}' in any safetensors file.")


def load_weight(repo_id: str, exact_key: str, shard_filename: str, dtype=torch.float32) -> torch.Tensor:
    sf_path = hf_hub_download(repo_id=repo_id, filename=shard_filename)
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        t = f.get_tensor(exact_key)
    return t.to(dtype)


# ---------- math helpers ----------
# ---------- math helpers ----------
def stable_rank_from_svals(s: torch.Tensor) -> float:
    """
    Compute the (numerical) stable rank of a matrix from its singular values.

    Definition:
        stable_rank(A) = ||A||_F^2 / ||A||_2^2
                       = (sum_i s_i^2) / (s_max^2),
    where s_i are the singular values of A and s_max = max_i s_i (the largest one).
    If `s` is provided in descending order (s[0] is the largest), this reduces to:
        stable_rank = sum(s**2) / (s[0]**2).

    Properties & interpretation:
    - 1 <= stable_rank(A) <= rank(A).
    - Invariant to orthonormal changes of basis.
    - Smaller when energy concentrates in top singular directions (more “spiky” spectrum);
      larger when energy is spread more evenly.

    Args:
        s (torch.Tensor): 1-D tensor of singular values (preferably sorted descending).

    Returns:
        float: The stable rank value. Returns 0.0 if the largest singular value is 0.
    """
    if s.numel() == 0:
        return 0.0
    s_max2 = float(s[0]) ** 2
    if s_max2 == 0.0:
        return 0.0
    return float((s ** 2).sum()) / s_max2


def full_svd(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # full_matrices=False returns thin SVD (U: m×k, Vh: k×n with k=min(m,n))
    # For numerical robustness, run in float32
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return U, S, Vh


def principal_angles(Q1: torch.Tensor, Q2: torch.Tensor) -> torch.Tensor:
    """
    Principal angles between subspaces spanned by columns of Q1 and Q2.
    Q1: (d, r1), Q2: (d, r2) with orthonormal columns preferred.
    Returns angles in radians, sorted ascending.
    """
    # Orthonormalize (in case caller didn't pass orthonormal)
    Q1, _ = torch.linalg.qr(Q1, mode="reduced")
    Q2, _ = torch.linalg.qr(Q2, mode="reduced")

    M = Q1.T @ Q2  # (r1, r2)
    # Singular values of M are cosines of principal angles
    s = torch.linalg.svdvals(M)
    s = torch.clamp(s, 0.0, 1.0)  # numerical safety
    angles = torch.arccos(s)
    # Sort from smallest to largest angle
    angles, _ = torch.sort(angles)
    return angles  # radians


def save_plot_svals(s_base: torch.Tensor, s_after: torch.Tensor, out_path_prefix: str, title_key: str):
    k = min(len(s_base), len(s_after))
    x = np.arange(1, k + 1)

    # linear y
    plt.figure()
    plt.plot(x, s_base[:k].cpu().numpy(), label="base")
    plt.plot(x, s_after[:k].cpu().numpy(), label="after")
    plt.xlabel("rank i")
    plt.ylabel("singular value σ_i")
    plt.title(f"Singular values (full) — {title_key}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_svals.png", dpi=200)
    plt.close()

    # log y for tail visibility
    plt.figure()
    plt.semilogy(x, s_base[:k].cpu().numpy(), label="base")
    plt.semilogy(x, s_after[:k].cpu().numpy(), label="after")
    plt.xlabel("rank i")
    plt.ylabel("singular value σ_i (log)")
    plt.title(f"Singular values (log) — {title_key}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_svals_log.png", dpi=200)
    plt.close()

    # relative change
    rel = (s_after[:k] - s_base[:k]) / (s_base[:k] + 1e-12)
    plt.figure()
    plt.plot(x, rel.cpu().numpy())
    plt.xlabel("rank i")
    plt.ylabel("relative change")
    plt.title(f"Relative change of singular values — {title_key}")
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_svals_rel.png", dpi=200)
    plt.close()


def summarize_svals(name: str, s: torch.Tensor, print_topn: int = 10):
    nuc = s.sum().item()
    fro = torch.sqrt((s ** 2).sum()).item()
    spec = s[0].item()
    sr = stable_rank_from_svals(s)
    cond = (s[0] / s[-1]).item() if s[-1] > 0 else float("inf")

    print(f"\n[{name}] singular values summary")
    print(f"- count: {len(s)}  (full SVD)")
    print(f"- spectral norm (||A||_2): {spec:.6g}")
    print(f"- nuclear norm (||A||_*): {nuc:.6g}")
    print(f"- Frobenius norm (||A||_F): {fro:.6g}")
    print(f"- stable rank: {sr:.6g}")
    print(f"- condition number (s_max/s_min): {cond:.6g}")
    topn = min(print_topn, len(s))
    print(f"- top-{topn} singular values:")
    print("  " + ", ".join([f"{x:.5g}" for x in s[:topn].tolist()]))


def save_plot_angles(angles_rad: torch.Tensor, out_path_prefix: str, title_key: str, which: str):
    deg = angles_rad.cpu().numpy() * (180.0 / np.pi)
    x = np.arange(1, len(deg) + 1)

    plt.figure()
    plt.plot(x, deg, marker=".")
    plt.xlabel("principal angle index")
    plt.ylabel("angle (degrees)")
    plt.title(f"Principal angles ({which}) — {title_key}")
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_angles_{which}.png", dpi=200)
    plt.close()


def generate_output_dir(base_model: str, after_model: str, layer: int, part: str, r: int) -> str:
    """
    Generate a meaningful output directory name based on experiment settings.
    
    Args:
        base_model: base model repo id
        after_model: after model repo id
        layer: layer number
        part: part name (e.g., q_proj)
        r: subspace dimension
    
    Returns:
        str: generated output directory path
    """
    # Extract meaningful parts from model names
    base_name = base_model.split("/")[-1] if "/" in base_model else base_model
    after_name = after_model.split("/")[-1] if "/" in after_model else after_model
    
    # Shorten common prefixes/suffixes for readability
    base_name = base_name.replace("-", "_")
    after_name = after_name.replace("-", "_")
    
    # Create directory name: base_vs_after_layerN_part_rR
    # dir_name = f"{after_name}_vs_{base_name}_layer{layer}_{part}_r{r}"
    dir_name = f"{after_name}_layer{layer}_{part}_r{r}"
    
    # Create under ./svd_results/ to keep organized
    output_dir = os.path.join("./svd_results", dir_name)
    
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, required=True)
    parser.add_argument("--after", type=str, required=True)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--part", type=str, default="q_proj",
                        help="q_proj | k_proj | v_proj | o_proj | up_proj | gate_proj | down_proj")
    parser.add_argument("--module", type=str, default="attn",
                        choices=["attn", "mlp"],
                        help="Whether to analyze attention (self_attn) or MLP module")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--r", type=int, default=64,
                        help="subspace dimension for principal angles (uses top-r singular vectors)")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory. If not specified, will be auto-generated based on experiment settings")
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--print_topn", type=int, default=10)
    args = parser.parse_args()
    
    # Auto-generate output directory if not specified
    if args.outdir is None:
        args.outdir = generate_output_dir(args.base, args.after, args.layer, args.part, args.r)
        print(f"Auto-generated output directory: {args.outdir}")
        # breakpoint()
    
    os.makedirs(args.outdir, exist_ok=True)
    
    # Set up logging to both terminal and file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.outdir, f"analysis_{timestamp}.log")
    tee_logger = TeeLogger(log_file)
    sys.stdout = tee_logger
    
    print(f"=" * 80)
    print(f"SVD Analysis Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"=" * 80)
    print(f"Base model: {args.base}")
    print(f"After model: {args.after}")
    print(f"Layer: {args.layer}")
    print(f"Module: {args.module}")
    print(f"Part: {args.part}")
    print(f"Dtype: {args.dtype}")
    print(f"Subspace dimension r: {args.r}")
    print(f"Output directory: {args.outdir}")
    print(f"Log file: {log_file}")
    print(f"=" * 80)
    print()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    # Construct key hint based on module type
    if args.module == "attn":
        key_hint = f"model.layers.{args.layer}.self_attn.{args.part}.weight"
    else:  # mlp
        key_hint = f"model.layers.{args.layer}.mlp.{args.part}.weight"

    # load base
    base_key, base_shard = resolve_weight_key(args.base, key_hint)
    W_base = load_weight(args.base, base_key, base_shard, dtype=dtype).float()

    # load after
    after_key, after_shard = resolve_weight_key(args.after, key_hint)
    W_after = load_weight(args.after, after_key, after_shard, dtype=dtype).float()

    if W_base.shape != W_after.shape:
        raise ValueError(f"Shape mismatch: base {tuple(W_base.shape)} vs after {tuple(W_after.shape)}")

    # full SVD (thin)
    with torch.no_grad():
        U_b, S_b, Vh_b = full_svd(W_base)
        U_a, S_a, Vh_a = full_svd(W_after)

    # summaries
    summarize_svals("BASE", S_b, print_topn=args.print_topn)
    summarize_svals("AFTER", S_a, print_topn=args.print_topn)
    
    # Save singular values to text file
    filename_prefix = args.prefix if args.prefix else f"layer{args.layer}_{args.part}"
    out_prefix = os.path.join(args.outdir, filename_prefix)
    
    k = min(len(S_b), len(S_a))
    s_base_np = S_b[:k].cpu().numpy()
    s_after_np = S_a[:k].cpu().numpy()
    idx = np.arange(1, k + 1, dtype=np.int32)
    
    sval_path = f"{out_prefix}_singular_values.txt"
    sval_data = np.column_stack((idx, s_base_np, s_after_np))
    np.savetxt(sval_path, sval_data, fmt=["%d", "%.10e", "%.10e"],
               header="index base_sval after_sval", comments="")
    print(f"\nSaved singular values to: {sval_path}")

    k = min(len(S_b), len(S_a))
    delta = (S_a[:k] - S_b[:k])
    rel = delta / (S_b[:k] + 1e-12)
    print("\n[DELTA] after - base (first 10)")
    print("  " + ", ".join([f"{x:.5g}" for x in delta[:10].tolist()]))
    print("[RELATIVE] (after - base)/base (first 10)")
    print("  " + ", ".join([f"{x:.5g}" for x in rel[:10].tolist()]))
    print(f"\nSpectral norm shift (σ1_after - σ1_base): {(S_a[0]-S_b[0]).item():.6g}")

    # save singular value plots
    title_key = f"\nBase: {args.base}\nAfter: {args.after}\n{base_key}"
    save_plot_svals(S_b, S_a, out_prefix, title_key)

    # principal angles of top-r subspaces
    r = min(args.r, U_b.size(1), U_a.size(1), Vh_b.size(0), Vh_a.size(0))
    if r <= 0:
        print("\n[r] must be positive; skip principal angles.")
        return

    # Left singular (U) subspaces
    angles_left = principal_angles(U_b[:, :r], U_a[:, :r])  # radians
    # Right singular (V) subspaces: Vh rows are v^T, so take transpose
    V_b = Vh_b.T
    V_a = Vh_a.T
    angles_right = principal_angles(V_b[:, :r], V_a[:, :r])

    # print quick stats
    def _stats(name: str, ang: torch.Tensor):
        deg = ang * (180.0 / np.pi)
        print(f"\n[{name}] principal angles (top-r={r}) summary (degrees)")
        print(f"- min/median/mean/max: {deg.min().item():.4f} / "
              f"{deg.median().item():.4f} / {deg.mean().item():.4f} / {deg.max().item():.4f}")
        # a common scalar: largest principal angle
        print(f"- largest principal angle: {deg.max().item():.4f} deg")
    _stats("LEFT (U)", angles_left)
    _stats("RIGHT (V)", angles_right)

    # save angle plots
    save_plot_angles(angles_left, out_prefix, title_key, which="left_U")
    save_plot_angles(angles_right, out_prefix, title_key, which="right_V")
    
    deg_left = torch.rad2deg(angles_left).cpu().numpy()
    deg_right = torch.rad2deg(angles_right).cpu().numpy()
    idx = np.arange(1, deg_left.size + 1, dtype=np.int32)
    angle_path = f"{out_prefix}_principal_angles_deg.txt"
    data = np.column_stack((idx, deg_left, deg_right))
    np.savetxt(angle_path, data, fmt=["%d", "%.6f", "%.6f"],
               header="index left_deg right_deg", comments="")
    

    print(f"\nSaved figures with prefix: {out_prefix}_*.png")
    print(f"Log saved to: {log_file}")
    print("=" * 80)
    print("Done.")
    
    # Restore stdout and close log file
    sys.stdout = tee_logger.terminal
    tee_logger.close()


if __name__ == "__main__":
    main()
