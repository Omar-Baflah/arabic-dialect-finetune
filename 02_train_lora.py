"""
02_train_lora.py

QLoRA fine-tune of the Gemma-4-12B community fine-tune on the dialect-
conditioned PALM data produced by 01_prepare_dataset.py.

Why LoRA/QLoRA instead of a full fine-tune: this is a 12B-parameter model.
A full fine-tune needs ~150GB+ VRAM (optimizer states etc). QLoRA trains a
small set of adapter weights on top of a 4-bit-quantized frozen base model,
which fits on a single 24GB GPU (RTX 3090/4090, A10, L4) and produces a
small (~50-200MB) adapter file.

BASE_MODEL below points at the *safetensors* build of the "heretic"
(abliterated/uncensored) variant of the fine-tune you picked
(llmfan46/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-uncensored-heretic),
not the GGUF repo — GGUF files cannot be used with transformers/peft for
training. This variant has its refusal/safety training stripped, on top of
the original base model already not being safety-aligned — add your own
guardrails if you build anything user-facing on it.

Known risk: this checkpoint uses Gemma 4's new "gemma4_unified" architecture.
It's recent, so:
  - You need a transformers build that supports it (see requirements.txt).
  - bitsandbytes 4-bit quantization support for brand-new architectures can
    lag behind. If quantized loading fails, set LOAD_IN_4BIT = False below
    and run in bf16 instead (needs ~28-30GB VRAM for the frozen base + LoRA,
    e.g. a single A100 40GB, or rent one on RunPod/Lambda/Vast.ai).
"""

import os

# Reduces allocator fragmentation from varying sequence lengths per batch on
# a nearly-full 12GB card. Must be set before CUDA initializes.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "llmfan46/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-uncensored-heretic"
OUTPUT_DIR = "gemma4-arabic-dialect-lora"

LOAD_IN_4BIT = True   # flip to False if bnb doesn't yet support gemma4_unified
MAX_SEQ_LEN = 768   # p99 token length in this dataset is ~750; 2048 was wasted headroom
NUM_EPOCHS = 2
LEARNING_RATE = 2e-4
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16   # effective batch size = 16
OPTIM = "paged_adamw_8bit"   # pages optimizer state to CPU RAM under memory pressure


def load_base_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        # Undo the fp32 upcast prepare_model_for_kbit_training applies to all
        # frozen params: the ~1B-param tied embedding table doesn't need it
        # since it's frozen, not a LoRA target, and the extra ~2GB doesn't fit
        # on a 12GB card.
        for param in model.parameters():
            if param.dtype == torch.float32 and not param.requires_grad:
                param.data = param.data.to(torch.bfloat16)
        torch.cuda.empty_cache()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    return model, tokenizer


def build_lora_config():
    # Standard target modules for Gemma-family attention + MLP blocks.
    # If model.named_modules() shows different proj names for gemma4_unified,
    # update this list to match (print the names once and check).
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def formatting_func(example):
    # SFTTrainer with a chat-template model: apply the tokenizer's chat
    # template to the "messages" field produced by 01_prepare_dataset.py.
    return example["messages"]


def main():
    model, tokenizer = load_base_model()

    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"},
    )

    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        optim=OPTIM,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=True,
        max_length=MAX_SEQ_LEN,
        gradient_checkpointing=True,
        report_to="none",
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        formatting_func=formatting_func,
        processing_class=tokenizer,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA adapter saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
