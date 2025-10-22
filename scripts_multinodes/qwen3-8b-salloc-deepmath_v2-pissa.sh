#!/usr/bin/env bash
# Run from the submit node while inside your salloc shell.
set -euo pipefail

#### env
source ~/miniconda3/etc/profile.d/conda.sh
conda activate best168
export TORCH_USE_CUDA_DSA=0
export CUDA_LAUNCH_BLOCKING=0
export WANDB_API_KEY=0162e19dc6318a6d9d478a5725918d81d726540a
export MASTER_PORT=29500
export NCCL_DEBUG=WARN

# Where each node has fast local disk; adjust to your cluster (/scratch, /local, /tmp)
LOCAL_SCRATCH_ROOT=${LOCAL_SCRATCH_ROOT:-/fsx/${USER}/local_cache}

# Make a unique tag for this run (fallback when SLURM_JOB_ID is missing)
JOB_TAG=${SLURM_JOB_ID:-"salloc-$(date +%Y%m%d-%H%M%S)-$$"}

# Bases (we’ll append the node shortname on each node)
TRITON_CACHE_BASE="${LOCAL_SCRATCH_ROOT}/triton_cache/${JOB_TAG}"
INDUCTOR_CACHE_BASE="${LOCAL_SCRATCH_ROOT}/torchinductor/${JOB_TAG}"
XDG_CACHE_BASE="${LOCAL_SCRATCH_ROOT}/xdg_cache/${JOB_TAG}"
# RAY_TMPDIR_BASE="${LOCAL_SCRATCH_ROOT}/ray/${JOB_TAG}"
export TRITON_CACHE_BASE
export INDUCTOR_CACHE_BASE
export XDG_CACHE_BASE
# export RAY_TMPDIR_BASE

# Create the base dirs on the head to avoid permission races
mkdir -p "$TRITON_CACHE_BASE" "$INDUCTOR_CACHE_BASE" "$XDG_CACHE_BASE" 


#### cluster layout (from salloc)
nodes_array=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node=${nodes_array[0]}
# IPv4 only; don't grab GPUs for probes
head_ip=$(srun --overlap -N1 -n1 -w "$head_node" \
  bash -lc 'hostname --ip-address | awk "{print \$1}"')
echo "[INFO] Head: $head_node  IP: $head_ip"

SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-192}
SLURM_GPUS_PER_TASK=${SLURM_GPUS_PER_TASK:-8}
port=6379
ip_head="${head_ip}:${port}"

#### clean stale ray (no GPUs needed)
for n in "${nodes_array[@]}"; do
  echo "[CLEAN] $n"
  srun --overlap -N1 -n1 -c1 --gres=gpu:0 -w "$n" bash -lc 'ray stop --force || true'
done

# #### === START RAY CLUSTER ===
# # IMPORTANT: start HEAD with GPUs so the raylet can advertise them.
# echo "[HEAD] starting ray on ${head_node} (with GPUs)"
# srun --overlap -N1 -n1 --gres=gpu:${SLURM_GPUS_PER_TASK} -w "$head_node" \
#   bash -lc "ray start --head \
#     --node-ip-address=${head_ip} --port=${port} \
#     --disable-usage-stats \
#     --num-cpus ${SLURM_CPUS_PER_TASK} \
#     --num-gpus ${SLURM_GPUS_PER_TASK} \
#     --block" &

# sleep 8

# #### start ray WORKERS on non-head nodes (use all GPUs)
# for n in "${nodes_array[@]}"; do
#   [[ "$n" == "$head_node" ]] && continue
#   echo "[WORKER] starting ray on ${n}"
#   srun --overlap -N1 -n1 --gres=gpu:${SLURM_GPUS_PER_TASK} -w "$n" \
#     bash -lc "ray start --address ${ip_head} \
#       --disable-usage-stats \
#       --num-cpus ${SLURM_CPUS_PER_TASK} \
#       --num-gpus ${SLURM_GPUS_PER_TASK} \
#       --block" &
#   sleep 3
# done


# Head node
echo "[HEAD] starting ray on ${head_node} (with GPUs)"
srun --overlap -N1 -n1 --gres=gpu:${SLURM_GPUS_PER_TASK} -w "$head_node" \
bash -lc '
  set -euo pipefail
  NODE_SHORT=$(hostname -s)
  # Derive per-node cache dirs
  TRITON_CACHE_DIR="'"$TRITON_CACHE_BASE"'/${NODE_SHORT}"
  TORCHINDUCTOR_CACHE_DIR="'"$INDUCTOR_CACHE_BASE"'/${NODE_SHORT}"
  XDG_CACHE_HOME="'"$XDG_CACHE_BASE"'/${NODE_SHORT}"
  VLLM_CACHE_DIR="${XDG_CACHE_HOME}/vllm"
  CUDA_CACHE_PATH="${XDG_CACHE_HOME}/cuda"

  mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" \
           "$VLLM_CACHE_DIR" "$CUDA_CACHE_PATH"

  # Export for Ray + child workers on this node
  export TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR XDG_CACHE_HOME
  export VLLM_CACHE_DIR CUDA_CACHE_PATH
  # (optional) keep default locking
  export TRITON_CACHE_DIR_NO_LOCKS=0

  # Helpful limits when compiling many kernels
  ulimit -n 1048576 || true

  echo "[CACHE] ${NODE_SHORT}:"
  echo "  TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
  echo "  TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
  echo "  XDG_CACHE_HOME=$XDG_CACHE_HOME"

  ray start --head \
    --node-ip-address='"$head_ip"' \
    --port='"$port"' \
    --disable-usage-stats \
    --num-cpus '"$SLURM_CPUS_PER_TASK"' \
    --num-gpus '"$SLURM_GPUS_PER_TASK"' \
    --block
' &

sleep 8

# Worker nodes
for n in "${nodes_array[@]}"; do
  [[ "$n" == "$head_node" ]] && continue
  echo "[WORKER] starting ray on ${n}"
  srun --overlap -N1 -n1 --gres=gpu:${SLURM_GPUS_PER_TASK} -w "$n" \
  bash -lc '
    set -euo pipefail
    NODE_SHORT=$(hostname -s)
    TRITON_CACHE_DIR="'"$TRITON_CACHE_BASE"'/${NODE_SHORT}"
    TORCHINDUCTOR_CACHE_DIR="'"$INDUCTOR_CACHE_BASE"'/${NODE_SHORT}"
    XDG_CACHE_HOME="'"$XDG_CACHE_BASE"'/${NODE_SHORT}"
    VLLM_CACHE_DIR="${XDG_CACHE_HOME}/vllm"
    CUDA_CACHE_PATH="${XDG_CACHE_HOME}/cuda"

    mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" \
             "$VLLM_CACHE_DIR" "$CUDA_CACHE_PATH"

    export TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR XDG_CACHE_HOME
    export VLLM_CACHE_DIR CUDA_CACHE_PATH
    export TRITON_CACHE_DIR_NO_LOCKS=0
    ulimit -n 1048576 || true

    echo "[CACHE] ${NODE_SHORT}:"
    echo "  TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
    echo "  TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
    echo "  XDG_CACHE_HOME=$XDG_CACHE_HOME"

    ray start --address '"$ip_head"' \
      --disable-usage-stats \
      --num-cpus '"$SLURM_CPUS_PER_TASK"' \
      --num-gpus '"$SLURM_GPUS_PER_TASK"' \
      --block
  ' &
  sleep 3
done


sleep 5
# Quick health readout (expect 32 GPUs)
srun --overlap -N1 -n1 -c1 --gres=gpu:0 -w "$head_node" bash -lc 'ray status || true'


#### === your DAPO run (driver on head; CPU-only; address=auto) ===
project_name='DAPO-Q3-Lora'
exp_name='DAPO-Q3-Lora-8b-base'
adv_estimator=grpo
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True 
kl_loss_coef=0.0
clip_ratio_low=0.2
clip_ratio_high=0.28
max_prompt_length=$((1024))
max_response_length=$((1024*8))
enable_overlong_buffer=True
overlong_buffer_len=$((1024*1))
overlong_penalty_factor=1.0
v_max_response_length=$((1024*8))

loss_agg_mode="token-mean"
enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=5
train_prompt_bsz=128
gen_prompt_bsz=$((train_prompt_bsz*2))
n_resp_per_prompt=16
train_prompt_mini_bsz=32
NNODES=2 # total nodes
NGPUS_PER_NODE=8
new_seed=42
strategy=fsdp2

# sparse fine-tuning
enable_grad_mask=False
# grad mask
enable_grad_mask_mode="all"
# mask_path=/fsx/hanqing/projects/reason-diff/compare_results_solid_plz/Qwen3-8B-base-vs-1e-4_step6_masks
mask_path=""
default_mask=ones
mask_mode=std
apply_mask_steps=0

# lora finetune, follow thinking machine
lora_r=32
lora_alpha=32
lora_init="pissa" # "lora"
lora_target_modules="all-linear"

# args
total_training_steps=521
save_freq=40
test_freq=20
lr=1e-5

# overlong_policy="raw_add" ["raw_add", "clamp_floor", "correct_only"]
overlong_policy="raw_add"
# overlong_policy="clamp_floor"
# overlong_policy="correct_only"

if [ "$lora_r" -gt "0" ]; then
  exp_name="${exp_name}-lora${lora_r}-${lora_init}"
fi

exp_name="${exp_name}-${overlong_policy}-lr${lr}-128"

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B-Base"}
CKPTS_DIR=${CKPTS_DIR:-"./ckpts/${project_name}/${exp_name}"}

TRAIN_FILE=${TRAIN_FILE:-"/fsx/hanqing/lucky_rl_v2/verl/data/deepmath/train.parquet"}
TEST_FILE="['./data/benchmarks/processed/aime24_processed.parquet', './data/benchmarks/processed/amc23_processed.parquet']"


# ── Eval / sampling ────────────────────────────────────────────────────────────
val_n=16            # fewer eval generations to cut overhead (was 32)
temperature=1.0
top_p=1.0
top_k=-1            # keep as int, not a quoted string
val_top_p=0.8 # set to 0.8 to reduce eval hallucination; 1.0 for more diversity
val_before_train=True

# ── Parallelism & packing ─────────────────────────────────────────────────────
sp_size=4
use_dynamic_bsz=True

# ── Sequence lengths (assumes you set max_* above) ────────────────────────────
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))

# ── Memory / sharding knobs ───────────────────────────────────────────────────
offload=False       # disable offload for 8B on 32 GPUs unless you're OOM
gen_tp=1            # rollout tensor-parallel; keep consistent with actor/ref if supported
fsdp_size=-1        # let FSDP2 decide or override explicitly in your config

echo "[RUN] launching driver on ${head_node}"
srun --overlap -N1 -n1 -c4 --gres=gpu:0 -w "$head_node" \
bash -lc "
  set -euo pipefail
  NODE_SHORT=\$(hostname -s)   # run on REMOTE node

  # guard: these must come from the outer shell
  : \"\${TRITON_CACHE_BASE:?missing}\"
  : \"\${INDUCTOR_CACHE_BASE:?missing}\"
  : \"\${XDG_CACHE_BASE:?missing}\"

  export TRITON_CACHE_DIR=\"\${TRITON_CACHE_BASE}/\${NODE_SHORT}\"
  export TORCHINDUCTOR_CACHE_DIR=\"\${INDUCTOR_CACHE_BASE}/\${NODE_SHORT}\"
  export XDG_CACHE_HOME=\"\${XDG_CACHE_BASE}/\${NODE_SHORT}\"

  # NEW: add these
  export VLLM_CACHE_DIR=\"\${XDG_CACHE_HOME}/vllm\"
  export CUDA_CACHE_PATH=\"\${XDG_CACHE_HOME}/cuda\"
  mkdir -p \"\$TRITON_CACHE_DIR\" \"\$TORCHINDUCTOR_CACHE_DIR\" \"\$XDG_CACHE_HOME\" \
           \"\$HF_HOME\" \"\$VLLM_CACHE_DIR\" \"\$CUDA_CACHE_PATH\"
  export TRITON_CACHE_DIR_NO_LOCKS=0
  ulimit -n 1048576 || true

  echo \"[CACHE] \${NODE_SHORT}:\"
  echo \"  TRITON_CACHE_DIR=\$TRITON_CACHE_DIR\"
  echo \"  TORCHINDUCTOR_CACHE_DIR=\$TORCHINDUCTOR_CACHE_DIR\"
  echo \"  XDG_CACHE_HOME=\$XDG_CACHE_HOME\"
  echo \"  VLLM_CACHE_DIR=\$VLLM_CACHE_DIR\"
  echo \"  CUDA_CACHE_PATH=\$CUDA_CACHE_PATH\"

  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate best168
  unset RAY_ADDRESS
  export RAY_ADDRESS=auto
  HYDRA_FULL_ERROR=1 python3 -m recipe.dapo.main_dapo \
    +ray_kwargs.ray_init.address=auto \
    actor_rollout_ref.actor.strategy=${strategy} \
    actor_rollout_ref.ref.strategy=${strategy} \
    actor_rollout_ref.model.lora_rank=${lora_r} \
    actor_rollout_ref.model.lora_alpha=${lora_alpha} \
    actor_rollout_ref.model.target_modules=all-linear \
    +actor_rollout_ref.model.lora_init=${lora_init} \
    critic.strategy=${strategy} \
    reward_model.strategy=${strategy} \
    data.train_files='${TRAIN_FILE}' \
    data.val_files='${TEST_FILE}' \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.filter_overlong_prompts=True \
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
    actor_rollout_ref.model.path='${MODEL_PATH}' \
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
    actor_rollout_ref.rollout.name=vllm \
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
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    +reward_model.overlong_buffer.overlong_policy=${overlong_policy} \
    'trainer.logger=[\"console\",\"wandb\"]' \
    trainer.project_name='${project_name}' \
    trainer.experiment_name='${exp_name}' \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.nnodes='${NNODES}' \
    trainer.val_before_train=True \
    trainer.test_freq=${test_freq} \
    trainer.save_freq=${save_freq} \
    trainer.val_before_train=${val_before_train} \
    actor_rollout_ref.rollout.enforce_eager=True \
    trainer.total_epochs=10 \
    trainer.total_training_steps=${total_training_steps} \
    trainer.default_local_dir='${CKPTS_DIR}' \
    trainer.resume_mode=auto \
    trainer.log_val_generations=10
"
