# Sparsity Analysis 使用说明

## 功能说明

`spsarsity_analysis.py` 用于分析模型在RL训练前后特定层权重的稀疏性变化。默认分析 MLP 的 down_proj 层（第 0, 3, 6, 9, 12, 15 层）。

## 核心功能

脚本使用 `update_sparsity_and_mask_full` 函数来计算两个权重矩阵之间的稀疏性：
- **Sparsity (稀疏性)**: 表示权重中未改变的元素比例
- 计算公式: `|t1 - t0| <= atol + rtol * max(|t0|, |t1|)`
- 如果满足上述条件，则认为该元素未改变

## 使用方法

### 基本命令

```bash
python spsarsity_analysis.py \
  --base <base_model> \
  --after <after_model> \
  --layers 0 3 6 9 12 15 \
  --part down_proj \
  --module mlp
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--base` | 基础模型的HuggingFace repo id | 必需 |
| `--after` | RL训练后模型的HuggingFace repo id | 必需 |
| `--layers` | 要分析的层索引列表 | `[0, 3, 6, 9, 12, 15]` |
| `--part` | 要分析的权重部分 | `down_proj` |
| `--module` | 模块类型: `attn` 或 `mlp` | `mlp` |
| `--atol` | 绝对容差 | `0.0` |
| `--rtol` | 相对容差 | `0.0` |
| `--dtype` | 数据类型: `float16`, `bfloat16`, `float32` | `float32` |
| `--outdir` | 输出目录 | `./sparsity_results` |

### 快速运行

使用提供的脚本：

```bash
# 编辑 run_sparsity.sh，取消注释你想运行的模型
bash run_sparsity.sh
```

## 示例

### 1. 分析 Search GRPO 模型的 MLP down_proj

```bash
python spsarsity_analysis.py \
  --base Qwen/Qwen2.5-7B-Instruct \
  --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 \
  --layers 0 3 6 9 12 15 \
  --part down_proj \
  --module mlp
```

### 2. 分析 Attention 层的 q_proj

```bash
python spsarsity_analysis.py \
  --base Qwen/Qwen2.5-7B-Instruct \
  --after VerlTool/search_r1_qa_em-qwen_qwen2.5-7b-grpo-n16-b512-64-t1.0-lr1e-6_global_step_100 \
  --layers 0 3 6 9 12 15 \
  --part q_proj \
  --module attn
```

### 3. 使用容差参数

```bash
python spsarsity_analysis.py \
  --base Qwen/Qwen2.5-7B-Instruct \
  --after AgentFlow/agentflow-planner-7b \
  --layers 0 3 6 9 12 15 \
  --part down_proj \
  --module mlp \
  --atol 1e-5 \
  --rtol 1e-3
```

## 输出结果

### 控制台输出

程序会实时显示每层的分析结果：

```
Layer 0: shape=(4096, 11008), sparsity=0.950000 (95.0000% unchanged)
Layer 3: shape=(4096, 11008), sparsity=0.920000 (92.0000% unchanged)
...
```

### 输出文件

1. **日志文件** (`sparsity_<model>_<timestamp>.log`)
   - 包含完整的运行日志

2. **JSON结果文件** (`sparsity_<model>_<timestamp>.json`)
   - 包含配置信息和详细结果
   - 可用于后续分析

```json
{
  "config": {
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "after_model": "VerlTool/...",
    "layers": [0, 3, 6, 9, 12, 15],
    ...
  },
  "results": {
    "0": {
      "sparsity": 0.95,
      "shape": [4096, 11008],
      "unchanged_ratio": 0.95,
      "changed_ratio": 0.05
    },
    ...
  }
}
```

## 结果解读

- **Sparsity (稀疏性)**: 接近1表示权重变化很小，接近0表示权重变化很大
- **Unchanged %**: 未改变的权重百分比
- **Changed %**: 改变的权重百分比

例如，sparsity=0.95 表示：
- 95% 的权重未改变（或改变在容差范围内）
- 5% 的权重发生了显著改变

## 支持的模型部分

### MLP 模块 (`--module mlp`)
- `down_proj`: MLP 的下投影层
- `up_proj`: MLP 的上投影层
- `gate_proj`: MLP 的门控投影层

### Attention 模块 (`--module attn`)
- `q_proj`: Query 投影
- `k_proj`: Key 投影
- `v_proj`: Value 投影
- `o_proj`: Output 投影

## 注意事项

1. 确保有足够的磁盘空间和内存来加载模型权重
2. 首次运行会从 HuggingFace 下载模型权重到缓存
3. 建议使用 `float32` 以获得最精确的结果
4. 可以通过 `atol` 和 `rtol` 调整稀疏性的敏感度

## 环境要求

```bash
pip install torch huggingface_hub safetensors
```
