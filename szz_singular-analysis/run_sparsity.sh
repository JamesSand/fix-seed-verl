#!/bin/bash

# Sparsity analysis for MLP down_proj layers (0, 3, 6, 9, 12, 15)

# Example 1: Search GRPO (step 100)
# base: Qwen/Qwen2.5-7B-Instruct
# after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100
echo "Running sparsity analysis for Search GRPO (step 100)..."
python spsarsity_analysis.py \
  --base Qwen/Qwen2.5-7B-Instruct \
  --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 \
  --layers 0 3 6 9 12 15 \
  --part down_proj \
  --module mlp \
  --atol 0.0 \
  --rtol 0.0 \
  --dtype float32


# Example 2: Search GRPO DAPO (step 140)
# base: Qwen/Qwen2.5-7B-Instruct 
# after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 
# echo "Running sparsity analysis for Search GRPO DAPO (step 140)..."
# python spsarsity_analysis.py \
#   --base Qwen/Qwen2.5-7B-Instruct \
#   --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 \
#   --layers 0 3 6 9 12 15 \
#   --part down_proj \
#   --module mlp \
#   --atol 0.0 \
#   --rtol 0.0 \
#   --dtype float32


# Example 3: AgentFlow
# base: Qwen/Qwen2.5-7B
# after: AgentFlow/agentflow-planner-7b
# echo "Running sparsity analysis for AgentFlow..."
# python spsarsity_analysis.py \
#   --base Qwen/Qwen2.5-7B \
#   --after AgentFlow/agentflow-planner-7b \
#   --layers 0 3 6 9 12 15 \
#   --part down_proj \
#   --module mlp \
#   --atol 0.0 \
#   --rtol 0.0 \
#   --dtype float32


# Example 4: SQLCoder
# base: Qwen2.5-Coder-7B-Instruct 
# after: VerlTool/sqlcoder-qwen2.5-coder-7b-instruct-grpo-n5-b256-t0.6-lr1e-6_global_step_60 
# echo "Running sparsity analysis for SQLCoder..."
# python spsarsity_analysis.py \
#   --base Qwen/Qwen2.5-Coder-7B-Instruct \
#   --after VerlTool/sqlcoder-qwen2.5-coder-7b-instruct-grpo-n5-b256-t0.6-lr1e-6_global_step_60 \
#   --layers 0 3 6 9 12 15 \
#   --part down_proj \
#   --module mlp \
#   --atol 0.0 \
#   --rtol 0.0 \
#   --dtype float32


echo "Sparsity analysis completed!"
