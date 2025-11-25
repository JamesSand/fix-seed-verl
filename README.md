# Fixed-Seed-Verl

## Prepare environment

Use the helper script to set up dependencies:
```bash
cd reproduce
bash cmd.sh
```

## Prepare dataset

Build the math dataset used by the recipes:
```bash
python examples/data_preprocess/math_dataset.py
```

## Fixing random seed (rollout + evaluation)

We added a seed-reset path that can deterministically set all relevant RNGs (python, numpy, torch, cuda/xpu/npu) before every vLLM rollout and before validation.

- Implementation:
  - [`verl/utils/random.py`](verl/utils/random.py): `reset_all_seeds(seed)` resets python/numpy/torch + available accelerators.
  - [`verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`](verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py): calls `reset_all_seeds(rollout_seed)` at the start of `generate_sequences` when `reset_seed_before_rollout` is true (sync vLLM).
  - [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py) (`_validate`): resets seed before running evaluation when `seed_reset.enable` is true.

- How to enable fixed seed (example, seed=42):
  - In your launch args add:
    ```
    seed_reset.enable=true
    seed_reset.seed=42
    ```
    This turns on seed reset for evaluation.
  - The following arguments will override the rollout seed and enable reset before rollout:
    ```
    actor_rollout_ref.rollout.reset_seed_before_rollout=true
    actor_rollout_ref.rollout.rollout_seed=42
    ```

- Example script:
  - [`recipe/dapo/szz_dpsk_fix_seed_yes.sh`](recipe/dapo/szz_dpsk_fix_seed_yes.sh) shows how to launch with the fixed seed enabled.
  - [`recipe/dapo/szz_dpsk_fix_seed_no.sh`](recipe/dapo/szz_dpsk_fix_seed_no.sh) shows how to launch with the fixed seed disabled.
