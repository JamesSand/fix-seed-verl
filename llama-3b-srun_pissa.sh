lora_rank=64
lora_alpha=64
lora_lr=5e-5
bsz=128

jobA=llama3.2-3b-salloc-math500-pissa-r${lora_rank}-a${lora_alpha}-${lora_lr}-bsz${bsz}
LOG=logs/${jobA}_%j_%N.log
srun -N1 -n1 -c192 -w h100-ai-p5en48xlarge-20 --gres=gpu:8 \
  --job-name $jobA \
  --output="$LOG" \
  --error="$LOG" \
  bash -lc "export EXP_NAME=${jobA}; export PORT=6379; bash ./scripts_multinodes/llama-3.2-3b-salloc-math500_v2-pissa.sh ${lora_rank} ${lora_alpha} ${lora_lr} ${bsz}" &