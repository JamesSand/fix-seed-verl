jobA=ds-1.5b-salloc-deepmath_v2-bs-1e-6-fp32
LOG=logs/${jobA}_%j_%N.log
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-26 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/ds-1.5b-salloc-deepmath_v2-bs-fp32.sh" &