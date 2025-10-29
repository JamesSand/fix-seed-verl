lora_rank=8
lora_alpha=8
lora_lr=1e-4

jobA=ds-1.5b-salloc-deepmath_v2-pissa-r${lora_rank}-a${lora_alpha}-${lora_lr}
LOG=logs/${jobA}_%j_%N.log
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-7 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/ds-1.5b-salloc-deepmath_v2-pissa.sh ${lora_rank} ${lora_alpha} ${lora_lr}" &