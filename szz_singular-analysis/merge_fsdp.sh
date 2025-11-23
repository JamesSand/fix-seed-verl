
# fp32
local_dir="/ssd2/zhizhou/workspace/Lucky_RL/ckpts/DAPO-FP32-Train/DAPO-Llama-3.2-3B-Instruct-full-lr1e-6/global_step_200/actor"
target_dir="/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp32"
target_dtype="fp32"

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir $local_dir \
    --target_dir $target_dir \
    --target_dtype $target_dtype # fp32, fp16, bf16

# # fp16
local_dir="/ssd2/zhizhou/workspace/Lucky_RL/ckpts/DAPO-FP32-Train/DAPO-Llama-3.2-3B-Instruct-full-lr1e-6-fp16/global_step_200/actor"
target_dir="/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16"
target_dtype="fp16"

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir $local_dir \
    --target_dir $target_dir \
    --target_dtype $target_dtype # fp32, fp16, bf16

# bf16
local_dir="/ssd2/zhizhou/workspace/Lucky_RL/ckpts/DAPO-FP32-Train/DAPO-Llama-3.2-3B-Instruct-full-lr1e-6-bf16/global_step_200/actor"
target_dir="/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-bf16"
target_dtype="bf16"

# TODO: write a for loop to merge all dtypeso

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir $local_dir \
    --target_dir $target_dir \
    --target_dtype $target_dtype # fp32, fp16, bf16

