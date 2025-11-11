#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quick test script to verify sparsity analysis functionality
Tests with synthetic data before running on actual models
"""

import torch
from spsarsity_analysis import update_sparsity_and_mask_full


def test_sparsity_function():
    """Test the sparsity function with known cases"""
    
    print("=" * 80)
    print("Testing update_sparsity_and_mask_full function")
    print("=" * 80)
    
    # Test 1: Identical tensors (sparsity should be 1.0)
    print("\nTest 1: Identical tensors")
    t0 = torch.randn(100, 100)
    t1 = t0.clone()
    sparsity, mask = update_sparsity_and_mask_full(t0, t1)
    print(f"  Expected: 1.0, Got: {sparsity:.6f}")
    assert abs(sparsity - 1.0) < 1e-6, "Test 1 failed!"
    print("  ✓ PASSED")
    
    # Test 2: Completely different tensors (sparsity should be 0.0)
    print("\nTest 2: Completely different tensors")
    t0 = torch.ones(100, 100)
    t1 = torch.zeros(100, 100)
    sparsity, mask = update_sparsity_and_mask_full(t0, t1)
    print(f"  Expected: 0.0, Got: {sparsity:.6f}")
    assert abs(sparsity - 0.0) < 1e-6, "Test 2 failed!"
    print("  ✓ PASSED")
    
    # Test 3: 50% changed
    print("\nTest 3: 50% changed tensors")
    t0 = torch.ones(100, 100)
    t1 = t0.clone()
    t1[:50, :] = 0  # Change first half
    sparsity, mask = update_sparsity_and_mask_full(t0, t1)
    print(f"  Expected: 0.5, Got: {sparsity:.6f}")
    assert abs(sparsity - 0.5) < 1e-6, "Test 3 failed!"
    print("  ✓ PASSED")
    
    # Test 4: Small changes within tolerance
    print("\nTest 4: Small changes within tolerance (rtol=0.01)")
    t0 = torch.ones(100, 100)
    t1 = t0 * 1.005  # 0.5% change
    sparsity, mask = update_sparsity_and_mask_full(t0, t1, rtol=0.01)
    print(f"  Expected: 1.0, Got: {sparsity:.6f}")
    assert abs(sparsity - 1.0) < 1e-6, "Test 4 failed!"
    print("  ✓ PASSED")
    
    # Test 5: Changes slightly above tolerance
    print("\nTest 5: Changes above tolerance (rtol=0.001)")
    t0 = torch.ones(100, 100)
    t1 = t0 * 1.005  # 0.5% change
    sparsity, mask = update_sparsity_and_mask_full(t0, t1, rtol=0.001)
    print(f"  Expected: 0.0, Got: {sparsity:.6f}")
    assert abs(sparsity - 0.0) < 1e-6, "Test 5 failed!"
    print("  ✓ PASSED")
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)


def test_mask_statistics():
    """Test mask and statistics"""
    
    print("\n" + "=" * 80)
    print("Testing mask statistics")
    print("=" * 80)
    
    t0 = torch.randn(50, 50)
    t1 = t0.clone()
    # Change a quarter of the elements
    t1[:25, :25] = torch.randn(25, 25)
    
    sparsity, mask = update_sparsity_and_mask_full(t0, t1)
    
    total_elements = mask.numel()
    unchanged_elements = mask.sum().item()
    changed_elements = total_elements - unchanged_elements
    
    print(f"\nTensor shape: {t0.shape}")
    print(f"Total elements: {total_elements}")
    print(f"Unchanged elements: {unchanged_elements} ({unchanged_elements/total_elements*100:.2f}%)")
    print(f"Changed elements: {changed_elements} ({changed_elements/total_elements*100:.2f}%)")
    print(f"Sparsity: {sparsity:.6f}")
    
    expected_sparsity = unchanged_elements / total_elements
    assert abs(sparsity - expected_sparsity) < 1e-6, "Sparsity calculation mismatch!"
    print("\n✓ Mask statistics correct!")


if __name__ == "__main__":
    test_sparsity_function()
    test_mask_statistics()
    print("\n" + "=" * 80)
    print("All validation tests completed successfully!")
    print("The sparsity analysis code is ready to use.")
    print("=" * 80)
