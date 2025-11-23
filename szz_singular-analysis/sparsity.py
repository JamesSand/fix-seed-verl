
import torch
from transformers import AutoModelForCausalLM
import sys
from datetime import datetime

import argparse

# before RL model: "unsloth/Llama-3.2-3B-Instruct"
# after RL model: /ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16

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


def main():
    
    parser = argparse.ArgumentParser(description="Sparsity Analysis Script")
    parser.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="fp32",
                        help="Data type configuration to use for the analysis.")
    args = parser.parse_args()
    
    # 配置：选择要测试的数据类型和模型路径
    DTYPE_CONFIG = args.dtype  # 可选: "fp32", "fp16", "bf16"
    
    # fp32
    if DTYPE_CONFIG == "fp32":
        MODEL_BEFORE_PATH = "unsloth/Llama-3.2-3B-Instruct"
        MODEL_AFTER_PATH  = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16"
        TORCH_DTYPE = torch.float32
        LOG_FILE = "sparsity_log_fp32.txt"

    # fp16
    elif DTYPE_CONFIG == "fp16":
        MODEL_BEFORE_PATH = "unsloth/Llama-3.2-3B-Instruct"
        MODEL_AFTER_PATH  = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16"
        TORCH_DTYPE = torch.float16
        LOG_FILE = "sparsity_log_fp16.txt"

    # bf16
    elif DTYPE_CONFIG == "bf16":
        MODEL_BEFORE_PATH = "unsloth/Llama-3.2-3B-Instruct"
        MODEL_AFTER_PATH  = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-bf16"
        TORCH_DTYPE = torch.bfloat16
        LOG_FILE = "sparsity_log_bf16.txt"

    else:
        raise ValueError(f"Unknown DTYPE_CONFIG: {DTYPE_CONFIG}")

    
    
    print("Loading before RL model...")
    model_before = AutoModelForCausalLM.from_pretrained(
        MODEL_BEFORE_PATH,
        torch_dtype=torch.float32,
        device_map="cpu"
    )

    print("Loading after RL model...")
    model_after = AutoModelForCausalLM.from_pretrained(
        MODEL_AFTER_PATH,
        torch_dtype=TORCH_DTYPE,
        device_map="cpu"
    )

    # Extract layer[0] q_proj weights
    print("\nExtracting layer[0] q_proj weights...")
    weight_before = model_before.model.layers[0].self_attn.q_proj.weight.data
    weight_after = model_after.model.layers[0].self_attn.q_proj.weight.data

    print(f"Weight shape: {weight_before.shape}")
    print(f"Weight dtype: {weight_before.dtype}")

    # Calculate sparsity with different thresholds
    print("\n" + "="*60)
    print("Testing sparsity with different thresholds:")
    print("="*60)
    
    print(f"Before Model name : {MODEL_BEFORE_PATH}")
    print(f"After  Model name : {MODEL_AFTER_PATH}")
    
    # fp16: 5e-4

    thresholds = [
        # (0.0, 0.0, "Exact match (atol=0, rtol=0)"),
        # (1e-2, 0.0, "atol=1e-2, rtol=0"),
        # (1e-3, 0.0, "atol=1e-3, rtol=0"),
        # (1e-4, 0.0, "atol=1e-4, rtol=0"),
        # (1e-5, 0.0, "atol=1e-5, rtol=0"),
        # (1e-6, 0.0, "atol=1e-6, rtol=0"),
        # (1e-7, 0.0, "atol=1e-7, rtol=0"),
        # (1e-8, 0.0, "atol=1e-8, rtol=0"),
        # (1e-9, 0.0, "atol=1e-9, rtol=0"),
        # (1e-10, 0.0, "atol=1e-10, rtol=0"),
        (0.0, 5e-4 , "atol=0, rtol=5e-4"),
    ]

    for atol, rtol, desc in thresholds:
        sparsity, mask = update_sparsity_and_mask_full(
            weight_before,
            weight_after,
            atol=atol,
            rtol=rtol
        )
        unchanged_count = mask.sum().item()
        total_count = mask.numel()
        changed_count = total_count - unchanged_count

        print(f"\n{desc}")
        print(f"  Sparsity (unchanged ratio): {sparsity:.6f} ({sparsity*100:.4f}%)")
        print(f"  Unchanged elements: {unchanged_count:,} / {total_count:,}")
        print(f"  Changed elements: {changed_count:,}")

    # # Additional statistics
    # print("\n" + "="*60)
    # print("Additional Statistics:")
    # print("="*60)
    # delta = (weight_after.float() - weight_before.float()).abs()
    # print(f"Max absolute difference: {delta.max().item():.6e}")
    # print(f"Mean absolute difference: {delta.mean().item():.6e}")
    # print(f"Median absolute difference: {delta.median().item():.6e}")
    # print(f"Min absolute difference: {delta.min().item():.6e}")


if __name__ == "__main__":
    main()



