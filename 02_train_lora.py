"""
02_train_lora.py

LoRA fine-tune of ALLaM-7B-Instruct-preview on the Saudi-dialect chat data
produced by 01_prepare_dataset.py.

--------------------------------------------------------------------------
Why this is shaped the way it is
--------------------------------------------------------------------------
* Base model: humain-ai/ALLaM-7B-Instruct-preview -- LlamaForCausalLM,
  7B params, vocab 64000, max_position_embeddings 4096, bf16, Apache-2.0.
  Plain Llama architecture, so nothing exotic is needed to train it.

* Loss on the answer only. ALLaM's chat template is Llama-2 style
  (`<s> [INST] ... [/INST] answer </s>`, system prompt inside `<<SYS>>`) and
  does NOT contain the `{% generation %}` / `{% endgeneration %}` markers that
  TRL's `assistant_only_loss=True` requires. Rather than patch the template,
  this script converts each example to TRL's *conversational prompt-completion*
  format ({"prompt": [...], "completion": [...]}), for which TRL masks the
  prompt tokens automatically (`completion_only_loss` defaults to True). Same
  result, nothing to break when the template changes upstream.

* ALLaM ships no pad token. It is set to <unk> rather than </s> so that
  padding can never be confused with a real end-of-turn during training.

* Precision is chosen from the GPU: bf16 LoRA on a 40GB+ card (A100/H100),
  4-bit QLoRA below that. Override with --4bit / --bf16.

Run:
    python 02_train_lora.py                  # full run, auto config
    python 02_train_lora.py --max-train 500  # 2-minute smoke test first
"""

import argparse
import json
import os
import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_MODEL = "humain-ai/ALLaM-7B-Instruct-preview"
OUTPUT_DIR = "allam-saudi-dialect-lora"
TRAIN_FILE = "data/train.jsonl"
VAL_FILE = "data/val.jsonl"

# Measured with ALLaM's own tokenizer over all 62,226 prepared examples
# (template applied): median 66 tokens, p99 163, longest 242. 256 truncates
# nothing at all, and short sequences are why this trains fast.
MAX_LENGTH = 256
# Block size used only when --packing is on; packing into 256-token blocks
# would waste most of the benefit.
PACKING_LENGTH = 1024
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4      # LoRA wants ~1e-4, not the 2e-5 of a full fine-tune
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def to_prompt_completion(example):
    """messages -> TRL conversational prompt-completion, so TRL masks the
    prompt and computes loss on the assistant turn only."""
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def gpu_profile():
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device found. This script needs a GPU.")
    name = torch.cuda.get_device_name(0)
    gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    return name, gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=0,
                    help="truncate the training set (smoke test)")
    ap.add_argument("--epochs", type=float, default=NUM_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=0,
                    help="per-device batch size (0 = pick from VRAM)")
    ap.add_argument("--grad-accum", type=int, default=0,
                    help="gradient accumulation steps (0 = pick from VRAM)")
    ap.add_argument("--4bit", dest="four_bit", action="store_true",
                    help="force 4-bit QLoRA")
    ap.add_argument("--bf16", dest="force_bf16", action="store_true",
                    help="force bf16 LoRA (no quantization)")
    ap.add_argument("--packing", action="store_true",
                    help="pack examples into full-length blocks. Faster, but "
                         "TRL's bfd packing turns on padding-free attention, "
                         "which needs FlashAttention 2/3 installed.")
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    args = ap.parse_args()

    gpu_name, vram_gb = gpu_profile()
    four_bit = args.four_bit or (vram_gb < 24 and not args.force_bf16)
    # Sequences are ~66 tokens on average, so batches can be large.
    batch_size = args.batch_size or (64 if vram_gb >= 70 else 32 if vram_gb >= 38 else 8)
    grad_accum = args.grad_accum or (1 if vram_gb >= 70 else 2 if vram_gb >= 38 else 8)

    print(f"GPU: {gpu_name} ({vram_gb:.0f} GB)")
    print(f"Mode: {'4-bit QLoRA' if four_bit else 'bf16 LoRA'} | "
          f"batch {batch_size} x grad_accum {grad_accum} "
          f"= effective {batch_size * grad_accum}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        # ALLaM defines <unk> but no pad token; using </s> as pad would blur
        # the end-of-turn signal the model is supposed to learn.
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = load_dataset("json", data_files={"train": TRAIN_FILE,
                                               "validation": VAL_FILE})
    dataset = dataset.map(to_prompt_completion,
                          remove_columns=dataset["train"].column_names)
    if args.max_train:
        dataset["train"] = dataset["train"].select(range(args.max_train))
    print(f"Train: {len(dataset['train'])}  Val: {len(dataset['validation'])}")

    quantization_config = None
    if four_bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        model_init_kwargs={"dtype": torch.bfloat16},
        max_length=PACKING_LENGTH if args.packing else MAX_LENGTH,
        packing=args.packing,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        optim="paged_adamw_8bit" if four_bit else "adamw_torch_fused",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=42,
        dataset_num_proc=4,
    )

    trainer = SFTTrainer(
        model=BASE_MODEL,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
        quantization_config=quantization_config,
    )

    # Sanity check: print one fully-templated example and confirm the prompt
    # is masked out of the loss. Cheap, and catches template mistakes before
    # burning GPU hours.
    sample = trainer.train_dataset[0]
    if "input_ids" in sample:
        labels = sample.get("labels") or sample.get("completion_mask")
        print("\n--- first training sequence (decoded) ---")
        print(tokenizer.decode(sample["input_ids"])[:800])
        if labels is not None:
            supervised = [t for t, keep in zip(sample["input_ids"], labels)
                          if keep not in (-100, 0)]
            print("--- tokens the loss is computed on ---")
            print(tokenizer.decode(supervised)[:400])
        print("-" * 60 + "\n")

    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(args.output_dir, "final_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nLoRA adapter saved to {args.output_dir}/")
    print("Next: python 03_test_inference.py")


if __name__ == "__main__":
    main()
