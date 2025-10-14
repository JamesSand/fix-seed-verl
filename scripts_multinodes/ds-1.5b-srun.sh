#!/usr/bin/env bash
# Run from the submit node while inside your salloc shell.
set -euo pipefail

#### === your DAPO run (driver on head; CPU-only; address=auto) ===
project_name='DAPO-DS1.5B'
exp_name='DAPO-DS1.5B'
adv_estimator=grpo
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0
clip_ratio_low=0.2
clip_ratio_high=0.28

# set tp short length as we find its responce is around 4k
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 9))
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 1))
overlong_penalty_factor=1.0
v_max_response_length=$((1024 * 9))


loss_agg_mode="token-mean"
enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=10
train_prompt_bsz=256
gen_prompt_bsz=$((train_prompt_bsz*2))
n_resp_per_prompt=12
train_prompt_mini_bsz=64
NNODES=1
NGPUS_PER_NODE=8

new_seed=42
strategy=fsdp2

# grad mask
enable_grad_mask=True
default_mask=ones
# grad mask
enable_grad_mask_mode="all"
# mask_path="/fsx/hanqing/projects/reason-diff/figs/compare_opt_bias/arch-coder-1.5b-try-0.5/.saved_principal_masks"
mask_path="/fsx/hanqing/projects/reason-diff/figs/compare_opt_bias/arch-coder-1.5b-try/.saved_principal_masks/"

# mask_spec='smallest50+principal' # smallestmean+principal or smallestmean
# mask_spec='smallestmean+principal' # smallestmean+principal or smallestmean: std
# mask_spec='principal_r256' # std or reverse
mask_spec="smallestmean"
note=${mask_spec}-0.5

mask_mode=std
# mask_mode=std_random
# mask_mode=reverse
# mask_mode=reverse_random
# mask_mode=std_random_50
apply_mask_steps=0 # only apply before 100 steps

echo ${mask_path}

exp_name="${exp_name}-${new_seed}-${mask_mode}-${note}"
if [[ "${enable_grad_mask}" == "False" ]]; then
  exp_name="${exp_name}-bs"
fi

# args
total_training_steps=501
save_freq=40
test_freq=20
lr=1e-6

# Paths
RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
# very important! please modify the max_position_embeddings in config.json to 32768 after downloading from huggingface
MODEL_PATH=${MODEL_PATH:-"deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"}
CKPTS_DIR=${CKPTS_DIR:-"./ckpts/${project_name}/${exp_name}"}


CKPTS_DIR=${CKPTS_DIR:-"./ckpts/${project_name}/${exp_name}"}
TRAIN_FILE="['./data/math_rl_48k/train.parquet']"
TEST_FILE="['./data/benchmarks/aime24.parquet', './data/benchmarks/amc23_modified.parquet']"


val_before_train=True

val_n=16
temperature=1.0; top_p=1.0; top_k=-1; val_top_p=0.7
sp_size=4; use_dynamic_bsz=True
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))
offload=True; gen_tp=1; fsdp_size=-1

python3 -m recipe.dapo.main_dapo \
  actor_rollout_ref.actor.strategy=${strategy} \
  actor_rollout_ref.ref.strategy=${strategy} \
  +actor_rollout_ref.actor.optim.enable_grad_mask=${enable_grad_mask} \
  +actor_rollout_ref.actor.optim.mask_path=${mask_path} \
  +actor_rollout_ref.actor.optim.default_mask=${default_mask} \
  +actor_rollout_ref.actor.optim.mask_mode=${mask_mode} \
  +actor_rollout_ref.actor.optim.apply_mask_steps=${apply_mask_steps} \
  +actor_rollout_ref.actor.optim.grad_mask_mode=${enable_grad_mask_mode} \
  +actor_rollout_ref.actor.optim.mask_spec=${mask_spec} \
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
  actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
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
  actor_rollout_ref.actor.optim.lr=${lr} \
  actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
  actor_rollout_ref.actor.optim.weight_decay=0 \
  actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
  actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=${actor_ppo_max_token_len} \
  actor_rollout_ref.rollout.temperature=${temperature} \
  actor_rollout_ref.rollout.top_p=${top_p} \
  actor_rollout_ref.rollout.top_k=${top_k} \
  actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
  actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
  actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n=${val_n} \
  actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
  +actor_rollout_ref.rollout.val_kwargs.response_length=${v_max_response_length} \
  reward_model.reward_manager=dapo \
  reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
  reward_model.overlong_buffer.len=${overlong_buffer_len} \
  reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
  trainer.logger=[\"console\",\"wandb\"] \
  trainer.project_name="${project_name}" \
  trainer.experiment_name="${exp_name}" \
  trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
  trainer.nnodes="${NNODES}" \
  trainer.val_before_train="${val_before_train}" \
  trainer.test_freq="${test_freq}" \
  trainer.save_freq="${save_freq}" \
  trainer.total_epochs=10 \
  trainer.total_training_steps="${total_training_steps}" \
  trainer.default_local_dir="${CKPTS_DIR}" \
  trainer.resume_mode=auto \
  trainer.log_val_generations=10
