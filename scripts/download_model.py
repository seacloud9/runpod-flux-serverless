#!/usr/bin/env python3
"""Download only the diffusers components of a FLUX repo into a directory.

Used by the Dockerfile when building with BAKE_MODEL=1. The FLUX.1-dev repo is
about 58 GB because it also ships single-file checkpoints (flux1-dev.safetensors,
ae.safetensors) that diffusers doesn't use. The patterns below keep about 34 GB.

The Hugging Face token is read from HF_TOKEN or from a token file. It is never
written into the target directory.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

DIFFUSERS_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "text_encoder_2/*",
    "tokenizer/*",
    "tokenizer_2/*",
    "transformer/*",
    "vae/*",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--target", required=True)
    p.add_argument("--token-file", help="file containing a Hugging Face token (e.g. a BuildKit secret)")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    if args.token_file and Path(args.token_file).is_file():
        token = Path(args.token_file).read_text().strip() or token

    path = snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        local_dir=args.target,
        allow_patterns=DIFFUSERS_PATTERNS,
        token=token,
    )
    # local_dir downloads leave a .cache/ metadata folder behind; it isn't needed at runtime.
    shutil.rmtree(Path(args.target) / ".cache", ignore_errors=True)
    print(f"downloaded {args.model_id}@{args.revision} to {path}")


if __name__ == "__main__":
    main()
