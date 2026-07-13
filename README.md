# Fine-tuning gemma-4-12B for Arabic dialect-conditioned answers

## What this does

A model that, when told "answer in Egyptian" or "answer in Saudi," actually
replies in that dialect. That's **dialect-conditioned generation**, not
dialect *classification* — the fine-tune teaches the model to change its
output style based on an instruction, using paired
(dialect instruction + question + dialect answer) examples.

- **Base model:** `llmfan46/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-uncensored-heretic`
  — the safetensors build of the "heretic"/abliterated, uncensored variant of
  the agentic fine-tune this project builds on. Apache 2.0, ungated.
  Refusal/safety training has been stripped from this variant — add your own
  guardrails for anything user-facing.
- **Dataset:** [PALM](https://huggingface.co/datasets/UBC-NLP/palm) (UBC-NLP),
  ACL 2025 Best Resource Paper. 15,794 train / 831 val rows after filtering,
  covering 22 Arab countries, MSA + dialectal Arabic, 20 topics. License:
  **CC BY-NC 4.0 (non-commercial)** — fine for personal/research use, don't
  ship a paid product on it without re-checking the license.
- **Method:** QLoRA — 4-bit quantized frozen base + LoRA adapters
  (rank 16, ~65.5M trainable params, 0.55% of the 12B total).

## Where we are right now

Training (`02_train_lora.py`) is **running**, started from the settings
described below. Two epochs over 15,794 examples, effective batch size 16,
checkpointing after each epoch to `gemma4-arabic-dialect-lora/`.

Once it finishes, the plan is:
1. `03_test_inference.py` — generate the same question in Egyptian, Gulf/Saudi,
   Levantine, and MSA and compare by ear whether the dialect actually shifted.
2. If it looks good, optionally `04_merge_and_export.py` to merge the adapter
   into the base weights and convert to GGUF for local use in llama.cpp /
   Ollama / LM Studio.

## Hardware reality check

| Approach | VRAM needed | Where to run |
|---|---|---|
| QLoRA (4-bit) | ~16-20GB | RTX 3090/4090 (24GB), RunPod/Vast.ai rental |
| LoRA in bf16 (no quantization) | ~28-32GB | A100 40GB, or rent one |
| Full fine-tune | 150GB+ | Don't — not worth it for this task |

`02_train_lora.py`'s defaults (`paged_adamw_8bit` optimizer, `MAX_SEQ_LEN =
768`) work fine on any GPU in this range and don't need to be changed just
because you have more VRAM than 12GB.

## If you want to change the approach

Everything below is a one-line edit in `02_train_lora.py` — no other file
needs to change.

- **You have a 24GB+ GPU and want it to run faster:** set
  `OPTIM = "adamw_torch"` (drop the CPU paging — you have room) and raise
  `GRAD_ACCUM_STEPS` down / `PER_DEVICE_BATCH_SIZE` up (e.g.
  `PER_DEVICE_BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 4` keeps the same
  effective batch size of 16 but does real batching instead of pure
  accumulation).
- **You want full-precision LoRA instead of 4-bit QLoRA** (needs ~28-30GB
  VRAM, e.g. an A100 40GB): set `LOAD_IN_4BIT = False`. Nothing else changes
  — `load_base_model()` already branches on that flag.
- **`bitsandbytes` fails to quantize `gemma4_unified`** (new architecture,
  4-bit support can lag): same fix, `LOAD_IN_4BIT = False`, plus a bigger GPU
  per the table above.
- **Training loss is still dropping fast at the end of epoch 2:** raise
  `NUM_EPOCHS`. **Eval loss rising while train loss falls:** you're
  overfitting — lower `NUM_EPOCHS` or `LEARNING_RATE` instead.
- **You want more/less of the dialect data:** `KEEP_MCQ = True` in
  `01_prepare_dataset.py` adds back multiple-choice rows (useful for
  Arabic-culture knowledge, not just dialect style) — re-run that script
  before re-running `02_train_lora.py`.
- **You want a different base model entirely:** change `BASE_MODEL` in all
  three of `02_train_lora.py`, `03_test_inference.py`, and
  `04_merge_and_export.py` (keep them in sync) — and confirm it's a
  safetensors repo, not GGUF (GGUF can't be loaded by `transformers`/`peft`
  for training).

## Bugs found and fixed along the way

- **PALM's `language_variety` is only ever `"MSA"` or `"DA"`** (generic
  "Dialectal Arabic") — it does not name the specific dialect. The real
  dialect has to come from the `country` column instead.
  `01_prepare_dataset.py` maps country → natural Arabic dialect phrasing
  (e.g. "أجب باللهجة المغربية كما يتحدث بها أهل المغرب" for Morocco) instead
  of leaking the raw `"DA"` code and an English country name into the
  system prompt.
- **`trl`'s `SFTConfig`** renamed `max_seq_length` → `max_length` in the
  installed version (1.8.0) — `02_train_lora.py` was written against an
  older API.
- **Windows console encoding** — the dataset-prep script's debug print of a
  sample Arabic example crashed under Windows' default cp1252 console;
  fixed by forcing UTF-8 stdout.
- **GGUF vs safetensors** — the base model was originally pointed at a GGUF
  repo, which can't be loaded by `transformers`/`peft` for training. Switched
  to the safetensors sibling repo the GGUF was quantized from.

## Setup (for reference / re-running from scratch)

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
huggingface-cli login            # paste a token from huggingface.co/settings/tokens
```

Then visit https://huggingface.co/datasets/UBC-NLP/palm and click **"Agree
and access repository"** — it's gated behind a click-through agreement that
can't be automated.

```bash
python 01_prepare_dataset.py   # -> data/train.jsonl, data/val.jsonl
python 02_train_lora.py        # -> gemma4-arabic-dialect-lora/
python 03_test_inference.py    # compare dialects side by side
python 04_merge_and_export.py  # optional: merge + prep for GGUF conversion
```

## Things worth knowing

- **Style fine-tune, not a knowledge fine-tune.** It teaches the model *how*
  to write in a dialect; it won't make it smarter or more factually accurate
  about Arabic culture.
- **Non-commercial license.** PALM is CC BY-NC 4.0 — keep this for
  personal/research use.
- **Reduced-refusal base model.** Add your own guardrails before anything
  user-facing.
- **22 countries available**, not just Egyptian/Saudi/Levantine — check
  `_meta.country` in `data/train.jsonl` for the exact labels PALM uses.
