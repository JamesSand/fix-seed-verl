import os
from huggingface_hub import HfApi

# get your token here
# https://huggingface.co/settings/tokens

# local_folder = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp32"

# local_folder = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-fp16"

local_folder = "/ssd2/zhizhou/workspace/Lucky_RL/fsdp_merged/llama-step200-bf16"
repo_id = "JameSand/Llama-BF16-math-step200"

print("Uploading to HF Hub...")
print(f"Local folder: {local_folder}")
print(f"Repo ID: {repo_id}")

api = HfApi(token=os.getenv("HF_TOKEN"))
api.upload_folder(
    folder_path=local_folder,
    repo_id=repo_id,
    repo_type="model",
)



