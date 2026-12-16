import os

from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id=os.environ.get("QWEN_VL_REPO", "Qwen/Qwen3-VL-4B-Instruct"),
    local_dir="/out",
    ignore_patterns=["*.md", ".gitattributes"],
)
print("saved", path, flush=True)
