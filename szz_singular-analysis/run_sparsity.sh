
# # fp32
python sparsity.py --dtype fp32 > sparsity_fp32.log 2>&1
# fp16
# python sparsity.py --dtype fp16 > sparsity_fp16.log 2>&1
# bf16
python sparsity.py --dtype bf16 > sparsity_bf16.log 2>&1

