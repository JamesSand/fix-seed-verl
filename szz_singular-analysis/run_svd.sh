

# conda activate verltool

#!/bin/bash

# Run the analysis
# Note: The Python script now automatically saves logs to the output directory
# If you want additional shell-level logging, you can use: | tee shell_output.log




# -------------------------------- DPO and other RLHF Analysis ---------------------------------

# # Run DPO analysis
# python svd_compare.py \
#   --base allenai/Llama-3.1-Tulu-3-8B-SFT \
#   --after allenai/Llama-3.1-Tulu-3-8B-DPO \
#   --layer 15 --part q_proj \
#   --r 512 

# # ORPO
# # base: mistralai/Mistral-7B-v0.1
# # after: kaist-ai/mistral-orpo-beta
# echo "Running ORPO analysis..."
# python svd_compare.py \
#   --base mistralai/Mistral-7B-v0.1 \
#   --after kaist-ai/mistral-orpo-beta \
#   --layer 15 --part q_proj \
#   --r 512

# # KTO
# # base: princeton-nlp/Llama-3-Base-8B-SFT
# # after: princeton-nlp/Llama-3-Base-8B-SFT-KTO
# echo "Running KTO analysis..."
# python svd_compare.py \
#   --base princeton-nlp/Llama-3-Base-8B-SFT \
#   --after princeton-nlp/Llama-3-Base-8B-SFT-KTO \
#   --layer 15 --part q_proj \
#   --r 512

# # SimPO
# # base: unsloth/llama-3-8b-Instruct
# # after: princeton-nlp/Llama-3-Instruct-8B-SimPO
# echo "Running SimPO analysis..."
# python svd_compare.py \
#   --base unsloth/llama-3-8b-Instruct \
#   --after princeton-nlp/Llama-3-Instruct-8B-SimPO \
#   --layer 15 --part q_proj \
#   --r 512

# # Prime
# # base: PRIME-RL/Eurus-2-7B-SFT
# # after: PRIME-RL/Eurus-2-7B-PRIME
# echo "Running Prime analysis..."
# python svd_compare.py \
#   --base PRIME-RL/Eurus-2-7B-SFT \
#   --after PRIME-RL/Eurus-2-7B-PRIME \
#   --layer 15 --part q_proj \
#   --r 512


# # --------------------------------- Tool Use RL Analysis ---------------------------------

# # base:Qwen/Qwen2.5-Math-7B 
# # after:GAIR/ToRL-7B  
# echo "Running ToRL 7B analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-Math-7B \
#   --after GAIR/ToRL-7B \
#   --layer 15 --part q_proj \
#   --r 512


# # base: Qwen/Qwen2.5-7B-Instruct
# # after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 
# echo "Running Search GRPO (step 100) analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B-Instruct \
#   --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 \
#   --layer 15 --part q_proj \
#   --r 512


# # base: Qwen/Qwen2.5-7B-Instruct 
# # after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 
# echo "Running Search GRPO DAPO (step 140) analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B-Instruct \
#   --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 \
#   --layer 15 --part q_proj \
#   --r 512


# # base: Qwen/Qwen2.5-7B
# # after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 
# echo "Running Search GRPO (step 100) analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B \
#   --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 \
#   --layer 15 --part q_proj \
#   --r 512


# # base: Qwen/Qwen2.5-7B  
# # after: VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 
# echo "Running Search GRPO DAPO (step 140) analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B \
#   --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6-dapo_global_step_140 \
#   --layer 15 --part q_proj \
#   --r 512


# # base: Qwen2.5-Coder-7B-Instruct 
# # after:VerlTool/sqlcoder-qwen2.5-coder-7b-instruct-grpo-n5-b256-t0.6-lr1e-6_global_step_60 
# echo "Running SQLCoder analysis (MLP down_proj)..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-Coder-7B-Instruct \
#   --after VerlTool/sqlcoder-qwen2.5-coder-7b-instruct-grpo-n5-b256-t0.6-lr1e-6_global_step_60 \
#   --layer 15 --part down_proj --module mlp \
#   --r 512


# # base: Qwen/Qwen3-8B 
# # after: VerlTool/SWE-Qwen3-8B-VT-grpo-n32-b256-t1.0-lr2e-6 
# echo "Running SWE-Qwen3 analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen3-8B \
#   --after VerlTool/SWE-Qwen3-8B-VT-grpo-n32-b256-t1.0-lr2e-6 \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# # base: Qwen/Qwen3-8B
# # after: VerlTool/deepsearch-qwen_qwen3-8b-grpo-n16-b128-t1.0-lr1e-6-new_global_step_70
# echo "Running DeepSearch analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen3-8B \
#   --after VerlTool/deepsearch-qwen_qwen3-8b-grpo-n16-b128-t1.0-lr1e-6-new_global_step_70 \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# # AgentFlow
# # before: Qwen/Qwen2.5-7B
# # after: AgentFlow/agentflow-planner-7b
# echo "Running AgentFlow analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B \
#   --after AgentFlow/agentflow-planner-7b \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# BASE_MODEL=unsloth/Llama-3.2-3B-Instruct
# AFTER_MODEL=JameSand/Llama-FP16-math-step200
# python svd_compare.py \
#   --base $BASE_MODEL \
#   --after $AFTER_MODEL \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# BASE_MODEL=unsloth/Llama-3.2-3B-Instruct
# AFTER_MODEL=JameSand/Llama-FP32-math-step200
# python svd_compare.py \
#   --base $BASE_MODEL \
#   --after $AFTER_MODEL \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# BASE_MODEL=unsloth/Llama-3.2-3B-Instruct
# AFTER_MODEL=JameSand/Llama-BF16-math-step200
# python svd_compare.py \
#   --base $BASE_MODEL \
#   --after $AFTER_MODEL \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

BASE_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
AFTER_MODEL='IffYuan/Embodied-R1-3B-Stage1'
python svd_compare.py \
  --base $BASE_MODEL \
  --after $AFTER_MODEL \
  --layer 15 --part down_proj --module mlp \
  --r 512

BASE_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
AFTER_MODEL="IffYuan/Embodied-R1-3B-v1"
python svd_compare.py \
  --base $BASE_MODEL \
  --after $AFTER_MODEL \
  --layer 15 --part down_proj --module mlp \
  --r 512

BASE_MODEL='IffYuan/Embodied-R1-3B-Stage1'
AFTER_MODEL="IffYuan/Embodied-R1-3B-v1"
python svd_compare.py \
  --base $BASE_MODEL \
  --after $AFTER_MODEL \
  --layer 15 --part down_proj --module mlp \
  --r 512


# # SFT model
# # base: Qwen/Qwen3-8B-Base
# # after: Kwai-Klear/Klear-Reasoner-8B-SFT
# echo "Running Klear Reasoner analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen3-8B-Base \
#   --after Kwai-Klear/Klear-Reasoner-8B-SFT \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# # RL model
# # base: Kwai-Klear/Klear-Reasoner-8B-SFT
# # after: Kwai-Klear/Klear-Reasoner-8B
# echo "Running Klear Reasoner RL analysis..."
# python svd_compare.py \
#   --base Kwai-Klear/Klear-Reasoner-8B-SFT \
#   --after Kwai-Klear/Klear-Reasoner-8B \
#   --layer 15 --part down_proj --module mlp \
#   --r 512

# # base: Qwen2.5-VL-7B-Instruct 
# # after: VerlTool/pixel_reasoner-7b-grpo-n8-b128-t1.0-lr1e-6-complex-reward-new_global_step_50
# echo "Running Pixel Reasoner analysis (MLP down_proj)..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-VL-7B-Instruct \
#   --after VerlTool/pixel_reasoner-7b-grpo-n8-b128-t1.0-lr1e-6-complex-reward-new_global_step_50 \
#   --layer 15 --part down_proj --module mlp \
#   --r 512 


# # -------------------------------- Agentic RL Analysis ---------------------------------


# # Agentic RL - WebShop
# # base: Qwen/Qwen2.5-7B-Instruct
# # after: langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop
# echo "Running GiGPO WebShop analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B-Instruct \
#   --after langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop \
#   --layer 15 --part q_proj \
#   --r 512

# # Agentic RL - ALFWorld
# # base: Qwen/Qwen2.5-7B-Instruct
# # after: langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld
# echo "Running GiGPO ALFWorld analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-7B-Instruct \
#   --after langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld \
#   --layer 15 --part q_proj \
#   --r 512



