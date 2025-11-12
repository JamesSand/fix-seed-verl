#!/usr/bin/env bash

# Zhizhou: These variables subject to change
learning_rate=${learning_rate:-1e-5}
MODEL_PATH=${MODEL_PATH:-"unsloth/Llama-3.2-3B-Instruct"}
# MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-0.6B-Base"}
# MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-4B-Base"}
# MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B-Base"}
# MODEL_PATH=${MODEL_PATH:-"deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"}

# "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

echo "learning_rate: ${learning_rate}"
echo "MODEL_PATH: ${MODEL_PATH}"
# Zhizhou: End 

# ==============================================================================
# Rollout Importance Sampling Configuration
# ==============================================================================

# Main control: Upper threshold for IS weights (null = disabled, float = enabled)
rollout_is_threshold=2.0

# Whether to apply IS weights to policy loss
# true = apply weights to loss, false = compute metrics only
rollout_is=false

# Lower threshold (null = auto-reciprocal, i.e., 1/upper = 0.5)
rollout_is_threshold_lower=null

# Aggregation level: token | sequence | geometric (experimental)
rollout_is_level=token

# Bounding mode: truncate (cap upper) | mask (zero outside bounds)
rollout_is_mode=truncate

# Catastrophic outlier veto threshold
rollout_is_veto_threshold=1e-4
# ==============================================================================

# export CUDA_VISIBLE_DEVICES=2,3

ray_temp_dir="/ssd1/zhizhou/workspace/ray_temp"
mkdir -p "${ray_temp_dir}"
export TMPDIR="${ray_temp_dir}"


model_basename=$(basename ${MODEL_PATH})

# Zhizhou: as long as this does not contain dummy. It will load both base and lora. 
sync_init_lora=True

# lora, we set lora rank and lora alpha to the same
lora_rank=64
lora_alpha=$lora_rank

project_name='DAPO-Qwen3-val-init-debug'
exp_name="AAA-Zhizhou-debug"


adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=512
max_response_length=$((1024 * 3))
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 1))
overlong_penalty_factor=1.0
v_max_response_length=$((1024 * 8)) # Zhizhou: This is never called
overlong_policy="raw_add"

loss_agg_mode="token-mean"

enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=5
train_prompt_bsz=32
gen_prompt_bsz=$((train_prompt_bsz * 2))
n_resp_per_prompt=8
train_prompt_mini_bsz=32

NNODES=1
NGPUS_PER_NODE=2
new_seed=42
strategy=fsdp2
total_training_steps=205

# BASE_DIR=/ssd2/zhizhou/workspace/verl

# Paths
RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"} # Zhizhou: Never called.
CKPTS_DIR=${CKPTS_DIR:-"./ckpts/${project_name}/${exp_name}"}

# # GSM8K dataset
# TRAIN_FILE=./data/gsm8k/train.parquet
# TEST_FILE=./data/gsm8k/test.parquet

# # math dataset
# TRAIN_FILE=${TRAIN_FILE:-"./data/math/train.parquet"}
# TEST_FILE=${TEST_FILE:-"./data/math/test.parquet"}
# # TEST_FILE=${TEST_FILE:-"./data/math/test_500.parquet"} 

# train with math, test with gsm8k and math500
TRAIN_FILE=${TRAIN_FILE:-"./data/math/train.parquet"}
TEST_FILE=${TEST_FILE:-["./data/gsm8k/test.parquet","./data/math500/test.parquet"]}

# # Hanqing dataset
# TRAIN_FILE=${TRAIN_FILE:-"./data/deepmath/train.parquet"}
# TEST_FILE="['./data/amc23/test.parquet', './data/aime25/test.parquet']"

val_before_train=True
val_n=4
# Algorithm
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7

# Performance Related Parameter
sp_size=1
use_dynamic_bsz=True
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))
offload=True
gen_tp=1
fsdp_size=-1

test_freq=5
save_freq=40



# actor_rollout_ref.model.use_shm=True \
# actor_rollout_ref.model.lora_init=pissa \
# actor_rollout_ref.model.lora_rank=32 \
# actor_rollout_ref.model.lora_alpha=32 \
# actor_rollout_ref.model.target_modules=all-linear \
# actor_rollout_ref.rollout.layered_summon=False \

LOG_DIR="./logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/${exp_name}.log"

HYDRA_FULL_ERROR=1 python3 -m recipe.dapo.main_dapo \
    actor_rollout_ref.actor.strategy=${strategy} \
    actor_rollout_ref.ref.strategy=${strategy} \
    critic.strategy=${strategy} \
    reward_model.strategy=${strategy} \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.truncation='left' \
    +data.seed=${new_seed} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.model.use_shm=True \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    algorithm.rollout_is_threshold=${rollout_is_threshold} \
    algorithm.rollout_is_threshold_lower=${rollout_is_threshold_lower} \
    algorithm.rollout_is=${rollout_is} \
    algorithm.rollout_is_level=${rollout_is_level} \
    algorithm.rollout_is_mode=${rollout_is_mode} \
    algorithm.rollout_is_veto_threshold=${rollout_is_veto_threshold} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=${learning_rate} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.sync_init_lora=${sync_init_lora} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=${val_n} \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.rollout.dtype=float32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=fp32 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    +critic.model.fsdp_config.mixed_precision.param_dtype=fp32 \
    +critic.model.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +critic.model.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    +reward_model.model.fsdp_config.mixed_precision.param_dtype=fp32 \
    +reward_model.model.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +reward_model.model.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    reward_model.overlong_buffer.log=True \
    +reward_model.overlong_buffer.overlong_policy=${overlong_policy} \
    trainer.logger=['console','wandb'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=${val_before_train} \
    trainer.test_freq=${test_freq} \
    trainer.save_freq=${save_freq} \
    trainer.total_epochs=999999999999 \
    trainer.total_training_steps=${total_training_steps} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=disable \
    trainer.log_val_generations=1 2>&1 | tee -a "$LOG_FILE"

exit ${PIPESTATUS[0]}





