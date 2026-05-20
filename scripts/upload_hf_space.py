#!/usr/bin/env python3
"""Create and upload Hugging Face Space (requires HF_TOKEN or prior `hf auth login`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_ID = os.environ.get("HF_SPACE", "MinhTien30122003/smart-fridge")

ALLOW_PATTERNS = [
    "app.py",
    "requirements.txt",
    "README.md",
    "LICENSE",
    "inference.py",
    "best_resnet50.pt",
    "smart_fridge/**",
    "docs/assets/**",
]


def main() -> int:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("pip install huggingface_hub")
        return 1

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    try:
        api.whoami()
    except Exception as exc:
        print(f"Not logged in: {exc}")
        print("Run: huggingface-cli login   OR   export HF_TOKEN=hf_...")
        return 1

    repo_id = SPACE_ID
    print(f"Creating Space repo if needed: {repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )

    print("Uploading files...")
    api.upload_folder(
        folder_path=str(REPO_ROOT),
        repo_id=repo_id,
        repo_type="space",
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=[".venv/**", "training/**", ".git/**"],
        commit_message="Deploy Smart Fridge Gradio demo",
    )
    print(f"Done: https://huggingface.co/spaces/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
