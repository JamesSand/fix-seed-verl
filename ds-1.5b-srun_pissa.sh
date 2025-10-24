jobA=ds-1.5b-salloc-deepmath_v2-pissa-1e-4
LOG=logs/${jobA}_%j_%N.log
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-21 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/ds-1.5b-salloc-deepmath_v2-pissa.sh" &