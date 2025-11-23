
import torch
from transformers import AutoModelForCausalLM
import sys
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

import argparse

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

# # default: Load the model on the available device(s)
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen2.5-VL-32B-Instruct", torch_dtype="auto", device_map="auto"
# )

# before RL model: "unsloth/Llama-3.2-3B-Instruct"
# after RL model: /ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16

# def update_sparsity_and_mask_full(
#     t0: torch.Tensor,
#     t1: torch.Tensor,
#     atol: float = 0.0,
#     rtol: float = 0.0,
#     eps: float = 1e-30,
# ):
#     """
#     Unchanged if |t1 - t0| <= atol + rtol * max(|t0|, |t1|)
#     Returns (sparsity, mask) where mask=True means unchanged.
#     """
#     t0_f = t0.to(torch.float32)
#     t1_f = t1.to(torch.float32)
#     delta  = (t1_f - t0_f).abs()
#     scale  = torch.maximum(t0_f.abs(), t1_f.abs()).clamp_min(eps)
#     thresh = atol + rtol * scale
#     # mask = 1 means unchanged
#     mask = delta <= thresh
#     changed = mask.numel() - mask.sum().item()
#     sparsity = 1.0 - changed / mask.numel()
#     return sparsity, mask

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
    t0_f = t0
    t1_f = t1
    delta  = (t1_f - t0_f).abs()
    mask = delta == 0
    return mask.float().mean().item(), mask
    
    # scale  = torch.maximum(t0_f.abs(), t1_f.abs()).clamp_min(eps)
    # thresh = atol + rtol * scale
    # # mask = 1 means unchanged
    # mask = delta <= thresh
    # changed = mask.numel() - mask.sum().item()
    # sparsity = 1.0 - changed / mask.numel()
    # return sparsity, mask



def main():
    
    model_name_base = "Qwen/Qwen2.5-VL-3B-Instruct"
    model_name_rl1 = 'IffYuan/Embodied-R1-3B-Stage1'
    model_name_rl2 = "IffYuan/Embodied-R1-3B-v1"
    
    # bf16
    load_dtype = torch.bfloat16
    
    # load model
    model_base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name_base,
        torch_dtype=load_dtype,
        device_map="cpu"
    )
    
    print(model_base)
    
    model_rl1 = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name_rl1,
        torch_dtype=load_dtype,
        device_map="cpu"
    )
    
    model_rl2 = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name_rl2,
        torch_dtype=load_dtype,
        device_map="cpu"
    )
    
    # # Define layer and weight info
    # layer_name = "Layer 0"
    # weight_name = "Q Projection"
    # def get_model_weights(model):
    #     return model.model.layers[0].self_attn.q_proj.weight.data
    
    # Define layer and weight info
    layer_name = "Layer 0"
    weight_name = "QKV Projection"
    def get_model_weights(model):
        return model.visual.blocks[0].attn.qkv.weight.data
    
    
    weight_base = get_model_weights(model_base)
    weight_rl1 = get_model_weights(model_rl1)
    weight_rl2 = get_model_weights(model_rl2)
    
    # compare
    atol = 0.0
    rtol = 1e-3
    
    # compare base rl1
    print("Comparing Base vs RL1:")
    sparsity_base_rl1, mask_base_rl1 = update_sparsity_and_mask_full(
        weight_base,
        weight_rl1,
        atol=atol,
        rtol=rtol
    )
    print(f"Sparsity: {sparsity_base_rl1:.4f}")
    
    # compare rl1 rl2
    print("Comparing RL1 vs RL2:")
    sparsity_rl1_rl2, mask_rl1_rl2 = update_sparsity_and_mask_full(
        weight_rl1,
        weight_rl2,
        atol=atol,
        rtol=rtol
    )
    print(f"Sparsity: {sparsity_rl1_rl2:.4f}")
    
    # compare base and rl2
    print("Comparing Base vs RL2:")
    sparsity_base_rl2, mask_base_rl2 = update_sparsity_and_mask_full(
        weight_base,
        weight_rl2,
        atol=atol,
        rtol=rtol
    )
    print(f"Sparsity: {sparsity_base_rl2:.4f}")
    
    # mask = 1 means changed
    mask_base_rl1 = ~mask_base_rl1
    mask_rl1_rl2 = ~mask_rl1_rl2
    mask_base_rl2 = ~mask_base_rl2
    
    # Visualize masks
    print("\nVisualizing sparsity masks...")
    
    # Create a single figure with 3 subplots arranged horizontally
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    
    # Subplot 1: Base vs RL1 mask
    mask_np = mask_base_rl1.cpu().numpy().astype(np.float32)
    im1 = axes[0].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[0].set_title(f'Base vs RL1\n{layer_name} - {weight_name}\nSparsity: {sparsity_base_rl1:.4f}', fontsize=16, fontweight='bold')
    axes[0].set_xlabel('Weight Dimension', fontsize=12)
    axes[0].set_ylabel('Weight Dimension', fontsize=12)
    cbar1 = plt.colorbar(im1, ax=axes[0])
    cbar1.set_label('Changed (1=True, 0=False)', fontsize=11)
    
    # Subplot 2: RL1 vs RL2 mask
    mask_np = mask_rl1_rl2.cpu().numpy().astype(np.float32)
    im2 = axes[1].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[1].set_title(f'RL1 vs RL2\n{layer_name} - {weight_name}\nSparsity: {sparsity_rl1_rl2:.4f}', fontsize=16, fontweight='bold')
    axes[1].set_xlabel('Weight Dimension', fontsize=12)
    axes[1].set_ylabel('Weight Dimension', fontsize=12)
    cbar2 = plt.colorbar(im2, ax=axes[1])
    cbar2.set_label('Changed (1=True, 0=False)', fontsize=11)
    
    # Subplot 3: Base vs RL2 mask
    mask_np = mask_base_rl2.cpu().numpy().astype(np.float32)
    im3 = axes[2].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[2].set_title(f'Base vs RL2\n{layer_name} - {weight_name}\nSparsity: {sparsity_base_rl2:.4f}', fontsize=16, fontweight='bold')
    axes[2].set_xlabel('Weight Dimension', fontsize=12)
    axes[2].set_ylabel('Weight Dimension', fontsize=12)
    cbar3 = plt.colorbar(im3, ax=axes[2])
    cbar3.set_label('Changed (1=True, 0=False)', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('sparsity_masks_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: sparsity_masks_comparison.png")
    
    # TODO: Calculate overlap between (Base vs RL1) and (RL1 vs RL2) masks
    print("\nCalculating overlap between masks...")
    
    # Overlap map: both masks are True (both changed)
    overlap_mask = mask_base_rl1 & mask_rl1_rl2
    
    # Calculate overlap statistics
    mask1_changed = mask_base_rl1.sum().item()
    mask2_changed = mask_rl1_rl2.sum().item()
    overlap_changed = overlap_mask.sum().item()
    total_elements = mask_base_rl1.numel()
    
    print(f"Base->RL1 changed elements: {mask1_changed} ({mask1_changed/total_elements*100:.2f}%)")
    print(f"RL1->RL2 changed elements: {mask2_changed} ({mask2_changed/total_elements*100:.2f}%)")
    print(f"Overlap changed elements: {overlap_changed} ({overlap_changed/total_elements*100:.2f}%)")
    
    # Calculate Jaccard similarity
    union = (mask_base_rl1 | mask_rl1_rl2).sum().item()
    jaccard_similarity = overlap_changed / union if union > 0 else 0.0
    print(f"Jaccard Similarity: {jaccard_similarity:.4f}")
    
    # Visualize overlap comparison
    print("\nVisualizing overlap comparison...")
    
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    
    # Subplot 1: Base vs RL1 mask
    mask_np = mask_base_rl1.cpu().numpy().astype(np.float32)
    im1 = axes[0].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[0].set_title(f'Base vs RL1\n{layer_name} - {weight_name}\nChanged: {mask1_changed/total_elements*100:.2f}%', 
                      fontsize=16, fontweight='bold')
    axes[0].set_xlabel('Weight Dimension', fontsize=12)
    axes[0].set_ylabel('Weight Dimension', fontsize=12)
    cbar1 = plt.colorbar(im1, ax=axes[0])
    cbar1.set_label('Changed (1=True, 0=False)', fontsize=11)
    
    # Subplot 2: RL1 vs RL2 mask
    mask_np = mask_rl1_rl2.cpu().numpy().astype(np.float32)
    im2 = axes[1].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[1].set_title(f'RL1 vs RL2\n{layer_name} - {weight_name}\nChanged: {mask2_changed/total_elements*100:.2f}%', 
                      fontsize=16, fontweight='bold')
    axes[1].set_xlabel('Weight Dimension', fontsize=12)
    axes[1].set_ylabel('Weight Dimension', fontsize=12)
    cbar2 = plt.colorbar(im2, ax=axes[1])
    cbar2.set_label('Changed (1=True, 0=False)', fontsize=11)
    
    # Subplot 3: Overlap mask
    mask_np = overlap_mask.cpu().numpy().astype(np.float32)
    im3 = axes[2].imshow(mask_np, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    axes[2].set_title(f'Overlap (Base→RL1 ∩ RL1→RL2)\n{layer_name} - {weight_name}\nOverlap: {overlap_changed/total_elements*100:.2f}% | Jaccard: {jaccard_similarity:.4f}', 
                      fontsize=16, fontweight='bold')
    axes[2].set_xlabel('Weight Dimension', fontsize=12)
    axes[2].set_ylabel('Weight Dimension', fontsize=12)
    cbar3 = plt.colorbar(im3, ax=axes[2])
    cbar3.set_label('Both Changed (1=True, 0=False)', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('sparsity_masks_overlap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: sparsity_masks_overlap.png")
    
    
    
    # # Calculate Jaccard similarity between the two masks
    # print("\nCalculating Jaccard similarity between masks...")
    
    # # Convert masks to boolean tensors
    # mask1_bool = mask_base_rl1.bool()
    # mask2_bool = mask_rl1_rl2.bool()
    
    # # Calculate intersection and union
    # intersection = (mask1_bool & mask2_bool).sum().item()
    # union = (mask1_bool | mask2_bool).sum().item()
    
    # # Calculate Jaccard similarity
    # jaccard_similarity = intersection / union if union > 0 else 0.0
    
    # print(f"\nJaccard Similarity between Base->RL1 and RL1->RL2 masks: {jaccard_similarity:.4f}")
    # print(f"Intersection: {intersection} elements")
    # print(f"Union: {union} elements")
    
    # # Additional statistics
    # mask1_unchanged = mask1_bool.sum().item()
    # mask2_unchanged = mask2_bool.sum().item()
    # total_elements = mask1_bool.numel()
    
    # print(f"\nMask Statistics:")
    # print(f"Base->RL1 changed elements: {mask1_unchanged} ({mask1_unchanged/total_elements*100:.2f}%)")
    # print(f"RL1->RL2 changed elements: {mask2_unchanged} ({mask2_unchanged/total_elements*100:.2f}%)")
    # print(f"Total elements: {total_elements}")
    
    

if __name__ == "__main__":
    main()



