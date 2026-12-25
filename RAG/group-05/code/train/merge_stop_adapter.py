"""Merge a trained stop-policy LoRA adapter for the existing vLLM launcher."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error(f"output directory is not empty: {output}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16, device_map="auto")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(output)
    print(output)


if __name__ == "__main__":
    main()
