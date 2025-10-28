
Llama 的实验

这些实验都是 2 GPU 的

A6000 200 步要接近 24hour

Step 1: prepare data

```bash
# train dataset
python examples/data_preprocess/math_dataset.py

# eval dataset
python examples/data_preprocess/test_gsm8k.py

python examples/data_preprocess/test_math500.py
```

Step 2: run training

```bash
# full param
bash recipe/dapo/szz_llama_full_lr1e-6.sh

bash recipe/dapo/szz_llama_full_lr3e-6.sh

bash recipe/dapo/szz_llama_full_lr5e-6.sh

# if we have time, we can run lr 1e-5
bash recipe/dapo/szz_llama_full_lr1e-5.sh

# lora
bash recipe/dapo/szz_llama_lora64_lr_1e-4.sh


bash recipe/dapo/szz_llama_lora64_lr_5e-5.sh

bash recipe/dapo/szz_llama_lora64_lr_1e-5.sh


# pissa 
bash recipe/dapo/szz_llama_pissa_lr_1e-4.sh

bash recipe/dapo/szz_llama_pissa_lr_1e-5.sh

bash recipe/dapo/szz_llama_pissa_lr_5e-5.sh



```


