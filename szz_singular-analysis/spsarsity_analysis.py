#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sparsity Analysis for MLP down_proj layers
Tests the sparsity of specific layers (0, 3, 6, 9, 12, 15) in MLP down projection
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Tuple

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open


# base1: Qwen/Qwen2.5-7B
# base2: Qwen/Qwen2.5-7B-Instruct
# after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 


def update_sparsity_and_mask_full(
    t0: torch.Tensor,
    t1: torch.Tensor,
    atol: float = 0.0,
    rtol: float = 0.0,
    eps: float = 1e-30,
):
    """
    Unchanged if |t1 - t0| <= atol + rtol * max(|t0|, |t1|)
    Returns (sparsity, mask) where mask=True means unchanged.
    """
    t0_f = t0.to(torch.float32)
    t1_f = t1.to(torch.float32)
    delta  = (t1_f - t0_f).abs()
    scale  = torch.maximum(t0_f.abs(), t1_f.abs()).clamp_min(eps)
    thresh = atol + rtol * scale
    mask = delta <= thresh
    changed = mask.numel() - mask.sum().item()
    sparsity = 1.0 - changed / mask.numel()
    return sparsity, mask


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
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


# ---------- HF weight locating ----------
def resolve_weight_key(repo_id: str, key_hint: str) -> Tuple[str, str]:
    """
    Resolve the exact weight key and shard filename from a HuggingFace model repo.
    """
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
    """
    Load a weight tensor from a HuggingFace model repository.
    """
    sf_path = hf_hub_download(repo_id=repo_id, filename=shard_filename)
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        t = f.get_tensor(exact_key)
    return t.to(dtype)


def analyze_layer_sparsity(
    base_model: str,
    after_model: str,
    layer: int,
    part: str = "down_proj",
    module: str = "mlp",
    atol: float = 0.0,
    rtol: float = 0.0,
    dtype=torch.float32
) -> Tuple[float, torch.Size]:
    """
    Analyze sparsity for a specific layer's weight.
    
    Returns:
        (sparsity, shape): sparsity value and tensor shape
    """
    # Construct key hint
    if module == "attn":
        key_hint = f"model.layers.{layer}.self_attn.{part}.weight"
    else:  # mlp
        key_hint = f"model.layers.{layer}.mlp.{part}.weight"
    
    # Load base weight
    base_key, base_shard = resolve_weight_key(base_model, key_hint)
    W_base = load_weight(base_model, base_key, base_shard, dtype=dtype)
    
    # Load after weight
    after_key, after_shard = resolve_weight_key(after_model, key_hint)
    W_after = load_weight(after_model, after_key, after_shard, dtype=dtype)
    
    if W_base.shape != W_after.shape:
        raise ValueError(f"Shape mismatch at layer {layer}: base {tuple(W_base.shape)} vs after {tuple(W_after.shape)}")
    
    # Calculate sparsity
    sparsity, _ = update_sparsity_and_mask_full(W_base, W_after, atol=atol, rtol=rtol)
    
    return sparsity, W_base.shape


def main():
    parser = argparse.ArgumentParser(description="Analyze sparsity of MLP down_proj layers")
    parser.add_argument("--base", type=str, required=True, help="Base model repo id")
    parser.add_argument("--after", type=str, required=True, help="After RL model repo id")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3, 6, 9, 12, 15],
                        help="List of layer indices to analyze")
    parser.add_argument("--part", type=str, default="down_proj",
                        help="Weight part to analyze (down_proj, up_proj, gate_proj, etc.)")
    parser.add_argument("--module", type=str, default="mlp", choices=["attn", "mlp"],
                        help="Module type: attn or mlp")
    parser.add_argument("--atol", type=float, default=0.0,
                        help="Absolute tolerance for sparsity calculation")
    parser.add_argument("--rtol", type=float, default=0.0,
                        help="Relative tolerance for sparsity calculation")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--outdir", type=str, default="./sparsity_results",
                        help="Output directory for results")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    # Set up logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    after_name = args.after.split("/")[-1] if "/" in args.after else args.after
    log_file = os.path.join(args.outdir, f"sparsity_{after_name}_{timestamp}.log")
    tee_logger = TeeLogger(log_file)
    sys.stdout = tee_logger
    
    # Print header
    print("=" * 80)
    print(f"Sparsity Analysis - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print(f"Base model:  {args.base}")
    print(f"After model: {args.after}")
    print(f"Layers:      {args.layers}")
    print(f"Module:      {args.module}")
    print(f"Part:        {args.part}")
    print(f"Dtype:       {args.dtype}")
    print(f"Atol:        {args.atol}")
    print(f"Rtol:        {args.rtol}")
    print(f"Output dir:  {args.outdir}")
    print(f"Log file:    {log_file}")
    print("=" * 80)
    print()
    
    # Map dtype
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    
    # Analyze each layer
    results = {}
    print(f"Analyzing {args.module}.{args.part} sparsity for layers: {args.layers}")
    print("-" * 80)
    
    for layer in args.layers:
        print(f"\nProcessing layer {layer}...", flush=True)
        try:
            sparsity, shape = analyze_layer_sparsity(
                base_model=args.base,
                after_model=args.after,
                layer=layer,
                part=args.part,
                module=args.module,
                atol=args.atol,
                rtol=args.rtol,
                dtype=dtype
            )
            
            results[layer] = {
                "sparsity": sparsity,
                "shape": list(shape),
                "unchanged_ratio": sparsity,
                "changed_ratio": 1.0 - sparsity
            }
            
            print(f"  Layer {layer}: shape={tuple(shape)}, sparsity={sparsity:.6f} ({sparsity*100:.4f}% unchanged)")
            
        except Exception as e:
            print(f"  Error processing layer {layer}: {e}")
            results[layer] = {"error": str(e)}
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n{'Layer':<10} {'Shape':<20} {'Sparsity':<15} {'Unchanged %':<15} {'Changed %'}")
    print("-" * 80)
    
    for layer in args.layers:
        if layer in results and "sparsity" in results[layer]:
            r = results[layer]
            shape_str = f"{tuple(r['shape'])}"
            sparsity = r['sparsity']
            unchanged_pct = sparsity * 100
            changed_pct = (1.0 - sparsity) * 100
            print(f"{layer:<10} {shape_str:<20} {sparsity:<15.6f} {unchanged_pct:<15.4f} {changed_pct:.4f}")
        else:
            print(f"{layer:<10} {'ERROR':<20}")
    
    # Calculate average sparsity
    valid_sparsities = [r["sparsity"] for r in results.values() if "sparsity" in r]
    if valid_sparsities:
        avg_sparsity = sum(valid_sparsities) / len(valid_sparsities)
        print("-" * 80)
        print(f"{'AVERAGE':<10} {'':<20} {avg_sparsity:<15.6f} {avg_sparsity*100:<15.4f} {(1-avg_sparsity)*100:.4f}")
    
    # Save results to JSON
    result_file = os.path.join(args.outdir, f"sparsity_{after_name}_{timestamp}.json")
    with open(result_file, 'w') as f:
        json.dump({
            "config": {
                "base_model": args.base,
                "after_model": args.after,
                "layers": args.layers,
                "module": args.module,
                "part": args.part,
                "atol": args.atol,
                "rtol": args.rtol,
                "dtype": args.dtype
            },
            "results": results,
            "timestamp": timestamp
        }, f, indent=2)
    
    print("\n" + "=" * 80)
    print(f"Results saved to: {result_file}")
    print(f"Log saved to: {log_file}")
    print("=" * 80)
    print("Done.")
    
    # Restore stdout and close log
    sys.stdout = tee_logger.terminal
    tee_logger.close()


if __name__ == "__main__":
    main()




