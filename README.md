
原本的 readme 被 backup 到了 [README_backup.md](./README_backup.md)

这是关于如何在 verl 上跑 Pissa 的说明

### 1 Prepare Environment

这个会帮你配置好环境以及 install requirements

```bash
cd reproduce
bash cmd.sh
```

### 2 Prepare dataset

```bash
python examples/data_preprocess/math_dataset.py
```

### 3 Run Pissa with verl

```bash
bash recipe/dapo/szz_dapo_qwen3_pissa_rolloutis_false.sh
```

如果想要训 LoRA，用下边的脚本

```bash
bash recipe/dapo/szz_dapo_qwen3_lora_rolloutis_false.sh
```

### 4 一些参数的解释

#### 4.1 关于 pissa 的参数

关于 pissa 的参数，参考 PEFT 关于 pissa 的说明 [link](https://github.com/huggingface/peft/blob/b10527e82c2171568f538f5b822817e8a753672a/examples/pissa_finetuning/README.md)

如果要使用 pissa，请使用下边这种方式
```
actor_rollout_ref.model.lora_init=pissa \
actor_rollout_ref.model.lora_rank=32 \
actor_rollout_ref.model.lora_alpha=32 \
actor_rollout_ref.model.target_modules=all-linear \
```

如果要使用 lora，请使用下边这种方式
```
actor_rollout_ref.model.lora_rank=32 \
actor_rollout_ref.model.lora_alpha=32 \
actor_rollout_ref.model.target_modules=all-linear \
```

注意！！！
如果你要用 LoRA，**不要** 在脚本里边设置 `actor_rollout_ref.model.lora_init` 这个参数。如果设置了这个参数，会导致 PEFT 不对 LoRA 进行零初始化。

#### 4.2 一些其他的参数

- `sync_init_lora` : [True / False] 是否在初始化阶段把 adaptor (LoRA 或者 Pissa 的权重) 和 base 权重都 push 到 vllm server 上。
  - 对于 LoRA 而言，这个 True 和 False 都一样，因为 LoRA 的初始化是 zero，所以是否推送 adaptor 到 vllm 都不影响 rollout 的结果。但是对于 Pissa 而言，这个必须是 True，因为 Pissa 的初始化不是 top-k 部分对应的权重拿出来放到 adaptor 里边，所以需要在第一次 rollout 之前把 adaptor 的权重也推送到 vllm 上边。

- `rollout_is` : [True / False] 是否使用 rollout importance sampling. 
  - 参考了这个 [blog](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda) 以及这个 [verl PR](https://github.com/volcengine/verl/pull/3694) 实现了 rollout 的 importance sampling。这个和 pissa 的实验无关，所以直接设置为 false 就好










