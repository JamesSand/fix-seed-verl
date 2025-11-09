
### How to run the code and dir name explanation

没有用什么特殊的环境，可能要装一个 matplotlib

```bash
pip install matplotlib
```

所有的运行脚本在 run.sh 里边。uncomment 掉你想运行的部分，就能直接运行

结果存储在 svd_results/ 目录下

命名规则是

```
<afterRLModelName>_layer<layer>_<weights-type>_r<principal-angel-rank>
```

### Models that I have tried

```



RL method: ORPO
Base model: mistralai/Mistral-7B-v0.1
After RL model: kaist-ai/mistral-orpo-beta

RL method: KTO
Base model: princeton-nlp/Llama-3-Base-8B-SFT
After RL model: princeton-nlp/Llama-3-Base-8B-SFT-KTO

RL method: SimPO
Base model: unsloth/llama-3-8b-Instruct
After RL model: princeton-nlp/Llama-3-Instruct-8B-SimPO

RL method: PRIME
Base model: PRIME-RL/Eurus-2-7B-SFT
After RL model: PRIME-RL/Eurus-2-7B-PRIME



RL method: Tool RL (Math, 1.5B)
Base model: Qwen/Qwen2.5-Math-1.5B
After RL model: GAIR/ToRL-1.5B

RL method: Tool RL (Math, 7B)
Base model: Qwen/Qwen2.5-Math-7B
After RL model: GAIR/ToRL-7B

RL method: Tool RL (Search, PPO)
Base model: Qwen/Qwen2.5-3B
After RL model: PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo

RL method: Tool RL (Search, GRPO)
Base model: Qwen/Qwen2.5-3B
After RL model: PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo
```

