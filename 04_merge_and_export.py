"""Merge the LoRA adapter into the base weights for standalone use or GGUF export.

Merges on CPU in bf16 by default (about 15 GB of RAM), which avoids merging a
bf16 adapter into a 4-bit base. GGUF conversion steps are in the README.

    python 04_merge_and_export.py
    python 04_merge_and_export.py --push-to-hub <user>/<repo>
"""

import argparse
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_MODEL = "humain-ai/ALLaM-7B-Instruct-preview"
ADAPTER_DIR = "allam-saudi-dialect-lora"
MERGED_DIR = "allam-saudi-dialect-merged"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER_DIR)
    ap.add_argument("--out", default=MERGED_DIR)
    ap.add_argument("--device", default="cpu",
                    help="'cpu' (default, ~15GB RAM) or 'auto' for GPU")
    ap.add_argument("--push-to-hub", default="",
                    help="repo id to upload the merged model to")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token

    print(f"Loading {BASE_MODEL} in bf16 on {args.device} ...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map=None if args.device == "cpu" else args.device,
    )

    print(f"Applying adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()

    merged.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)
    print(f"Merged model saved to {args.out}/")

    if args.push_to_hub:
        print(f"Uploading to https://huggingface.co/{args.push_to_hub} ...")
        merged.push_to_hub(args.push_to_hub, private=args.private)
        tokenizer.push_to_hub(args.push_to_hub, private=args.private)
        print("Upload complete.")

    print("\nNext: convert to GGUF with llama.cpp (see the README).")


if __name__ == "__main__":
    main()
