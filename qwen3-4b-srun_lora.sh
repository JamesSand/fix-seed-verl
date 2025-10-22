jobA=qwen3-4b-salloc-deepmath_v2-lora-1e-5-eager
LOG=logs/${jobA}_%j_%N.out
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-26 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/qwen3-4b-salloc-deepmath_v2-lora.sh" &