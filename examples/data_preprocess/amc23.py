# aime2024_add_system.py
from pathlib import Path
from datasets import load_dataset

# ====== CONFIG =====
IN_FILE = Path("/fsx/hanqing/lucky_rl_v2/verl/data/benchmarks/amc23_modified.parquet")
NAME = "amc23"
OVERWRITE_IN_PLACE = False
SYSTEM_PROMPT = r"Please reason step by step, and put your final answer within \boxed{}."
instruction_following = "Let's think step by step and output the final answer within \\boxed{}."
# ===================

if not IN_FILE.exists():
    raise FileNotFoundError(f"Parquet not found: {IN_FILE}")

# Decide output dir
OUT_DIR = IN_FILE.parent if OVERWRITE_IN_PLACE else (IN_FILE.parent / "processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / f"{NAME}_processed.parquet"

# Load (single parquet -> DatasetDict with a single split, usually 'train')
ds = load_dataset("parquet", data_files=str(IN_FILE))

def add_system(example):
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    prompt = example.get("prompt", [])
    if not isinstance(prompt, list):
        prompt = [prompt] if prompt else []
    # Idempotent: if first message is the same system prompt, keep as-is
    if prompt and prompt[0].get("role") == "system" and SYSTEM_PROMPT in prompt[0].get("content", ""):
        example["prompt"] = prompt
    else:
        example["prompt"] = [sys_msg] + prompt
    
    # add insutruction if missing

    if "Let's" not in example["prompt"][1].get("content", ""):
        example["prompt"][1]["content"] = example["prompt"][1]["content"] + " " + instruction_following

    return example

for split in ds.keys():  # e.g., 'train'
    ds[split] = ds[split].map(add_system, desc=f"Adding system prompt → {split}")
    ds[split].to_parquet(str(OUT_PATH))

    # Quick peek
    first = ds[split][0]
    print(f"[{split}] saved to {OUT_PATH}")
    for i, m in enumerate(first["prompt"][:2]):
        role = m.get("role", "?")
        content = m.get("content", "")
        print(f"  {i}: ({role}) {content[:120]}{'...' if len(content) > 120 else ''}")
