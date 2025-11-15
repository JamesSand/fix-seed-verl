lora_lr=1e-6
bsz=128
jobA=llama3.2-3b-salloc-math500-bs-${lora_lr}-bsz${bsz}-fp32
LOG=logs/${jobA}_%j_%N.log
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-27 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/llama-3.2-3b-salloc-math500_v2-bs-fp32.sh ${lora_lr} ${bsz}" &