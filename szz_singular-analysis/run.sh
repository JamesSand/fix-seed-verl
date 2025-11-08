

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

# ORPO
# base: mistralai/Mistral-7B-v0.1
# after: kaist-ai/mistral-orpo-beta
echo "Running ORPO analysis..."
python svd_compare.py \
  --base mistralai/Mistral-7B-v0.1 \
  --after kaist-ai/mistral-orpo-beta \
  --layer 15 --part q_proj \
  --r 512

# KTO
# base: princeton-nlp/Llama-3-Base-8B-SFT
# after: princeton-nlp/Llama-3-Base-8B-SFT-KTO
echo "Running KTO analysis..."
python svd_compare.py \
  --base princeton-nlp/Llama-3-Base-8B-SFT \
  --after princeton-nlp/Llama-3-Base-8B-SFT-KTO \
  --layer 15 --part q_proj \
  --r 512

# SimPO
# base: unsloth/llama-3-8b-Instruct
# after: princeton-nlp/Llama-3-Instruct-8B-SimPO
echo "Running SimPO analysis..."
python svd_compare.py \
  --base unsloth/llama-3-8b-Instruct \
  --after princeton-nlp/Llama-3-Instruct-8B-SimPO \
  --layer 15 --part q_proj \
  --r 512

# Prime
# base: PRIME-RL/Eurus-2-7B-SFT
# after: PRIME-RL/Eurus-2-7B-PRIME
echo "Running Prime analysis..."
python svd_compare.py \
  --base PRIME-RL/Eurus-2-7B-SFT \
  --after PRIME-RL/Eurus-2-7B-PRIME \
  --layer 15 --part q_proj \
  --r 512


# --------------------------------- Tool Use RL Analysis ---------------------------------

# # Tool RL on Math problems
# # base model: Qwen/Qwen2.5-Math-1.5B
# # after model: GAIR/ToRL-1.5B 
# echo "Running Tool RL Math analysis..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-Math-1.5B \
#   --after GAIR/ToRL-1.5B \
#   --layer 15 --part q_proj \
#   --r 512

# # Tool RL in math problem
# # base: Qwen/Qwen2.5-Math-7B
# # after: GAIR/ToRL-7B
# echo "Running Tool RL Math analysis (7B)..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-Math-7B \
#   --after GAIR/ToRL-7B \
#   --layer 15 --part q_proj \
#   --r 512


# # Tool RL on search problem (PPO)
# # base model: Qwen/Qwen2.5-3B 
# # after model1: PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo 
# echo "Running Tool RL Search analysis (PPO)..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-3B \
#   --after PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo \
#   --layer 15 --part q_proj \
#   --r 512


# # Tool RL on search problem (GRPO)
# # base model: Qwen/Qwen2.5-3B 
# # after model2: PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo
# echo "Running Tool RL Search analysis (GRPO)..."
# python svd_compare.py \
#   --base Qwen/Qwen2.5-3B \
#   --after PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo \
#   --layer 15 --part q_proj \
#   --r 512
