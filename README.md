<div align="center">

# Saudi Dialect Fine-Tune for ALLaM-7B

*LoRA fine-tuning of ALLaM-7B-Instruct so it answers in Najdi and Hijazi Saudi dialect instead of Modern Standard Arabic.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.x-FFD21E?logo=huggingface&logoColor=black)
![TRL](https://img.shields.io/badge/TRL-1.9%2B-555)

[Overview](#overview) · [Dataset](#dataset) · [Training](#training) · [Getting started](#getting-started) · [Evaluation](#evaluation) · [Limitations](#limitations)

</div>

## Overview

Arabic chat models default to Modern Standard Arabic even when the user writes in dialect. This project fine-tunes [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) (Llama architecture, 7B parameters, Apache-2.0) with LoRA on Saudi conversational data, so that it replies in Najdi or Hijazi dialect naturally.

> [!NOTE]
> **Status:** the data pipeline is complete and tested. A training run was started and stopped before it finished, so there is no trained adapter or evaluation result yet. The numbers below describe the prepared dataset, not model quality.

## Pipeline

```mermaid
flowchart LR
    R[data/raw/*.json<br/>62,564 records] --> P[01_prepare_dataset.py<br/>pairs, cleaning, dedup]
    P --> S[split by conversation<br/>union-find]
    S --> T[train.jsonl / val.jsonl<br/>60,889 / 1,337]
    T --> L[02_train_lora.py<br/>LoRA or QLoRA, TRL SFTTrainer]
    L --> A[LoRA adapter]
    A --> I[03_test_inference.py<br/>base vs tuned]
    A --> M[04_merge_and_export.py<br/>merged weights, GGUF]
```

| Script | Purpose |
|---|---|
| `01_prepare_dataset.py` | Raw corpus to `data/train.jsonl`, `val.jsonl`, `pretrain.jsonl`, `stats.json` |
| `02_train_lora.py` | LoRA fine-tune, writes `allam-saudi-dialect-lora/` |
| `03_test_inference.py` | Fixed prompt set with a dialect-marker check; `--compare` runs the untuned base too |
| `04_merge_and_export.py` | Merges the adapter into the base weights for standalone use or GGUF |

## Dataset

The raw corpus (not included in this repository) has 62,564 records under one schema, but they are two different kinds of record:

| Kind | Count | `word` | `examples` |
|---|---|---|---|
| Lexicon | ~780 | a headword (1–3 tokens) | usage sentences containing it |
| Turn | ~60k | one utterance from a conversation | the **neighbouring turns** of that conversation |

For turn records, `examples` is not "examples of the word" but the turns before and after it. I checked the ordering statistically over 29k records:

- **Two examples** are `[previous turn, word, next turn]`. Greeting openers appear in `examples[0]` 3.2% of the time, versus 1.0% for `word` and 0.16% for `examples[1]`. Questions decay 29% → 22% → 18% across the three slots.
- **One example** is `[word, next turn]`. `examples[0]` opens with an acknowledgement (ايوه / صح / والله …) 32.6% of the time, versus 8.9% for `word`.

That ordering turns a pile of sentences into real prompt/response pairs.

### What the preparation produces

`python 01_prepare_dataset.py` writes **62,226 chat examples** (60,889 train / 1,337 val), plus `data/pretrain.jsonl` with 71,480 unique utterances for optional continued pretraining.

| Task | Examples |
|---|---|
| `dialogue` (turn → next turn) | 56,680 |
| `completion` (finish this sentence in dialect) | 4,000 |
| `lexicon_usage` / `meaning` / `synonym` / `related` | 1,546 |

By dialect: Najdi 40,429 · Hijazi 21,267 · Saudi (both or unlabelled) 530.

What was dropped:
- 12,429 duplicate pairs, from consecutive records overlapping on shared turns
- 17,431 utterances with no neighbours beyond the completion cap
- 172 forum/SEO boilerplate lines
- 28 records marked offensive or vulgar (use `--keep-registers` to keep them)

> [!IMPORTANT]
> The 62,564 records are only **9,377 distinct conversations** stored as overlapping windows. Splitting train/val per record leaked badly: 42% of validation answers also appeared as training targets. The split is done per conversation (union-find over shared utterances), and after that 0% of validation utterances appear in train.

Other choices:
- **System prompts:** 70% of examples have an explicit "answer in <dialect>" system prompt and 30% have none, so the model also learns to default to dialect.
- **Spelling:** cleaning keeps hamza and ta marbuta as written. The flattened `word_key` field is only a search key.

## Training

Loss is computed on the assistant turn only. ALLaM's chat template has no `{% generation %}` markers, so TRL's `assistant_only_loss=True` cannot work. Instead, each example is converted to TRL's prompt-completion format, where the prompt is masked automatically. The script prints the first templated sequence and the exact tokens the loss is computed on before training starts.

**Defaults:**
- LoRA r=32, alpha=64, dropout 0.05, on all attention and MLP projections
- Learning rate 1e-4 with a cosine schedule, 2 epochs
- `max_length=256` (the longest example is 242 tokens, so nothing is truncated)

Precision and batch size are picked from GPU memory:

| VRAM | Mode | Batch × accumulation |
|---|---|---|
| ≥ 70 GB | bf16 LoRA | 64 × 1 |
| ≥ 38 GB | bf16 LoRA | 32 × 2 |
| < 24 GB | 4-bit QLoRA | 8 × 8 |

Override with `--4bit`, `--bf16`, `--batch-size` and `--grad-accum`. ALLaM has no pad token, so `<unk>` is used rather than `</s>`, which keeps padding from blurring the end-of-turn signal.

## Getting started

Requires an NVIDIA GPU. 4-bit QLoRA (`bitsandbytes`) needs Linux.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python 01_prepare_dataset.py                 # needs the raw corpus in data/raw/
python 02_train_lora.py --max-train 500      # smoke test first
python 02_train_lora.py                      # full run
python 03_test_inference.py --compare        # base vs tuned, side by side
python 04_merge_and_export.py                # merged weights
```

> [!TIP]
> `--packing` trains faster but enables TRL's padding-free attention, which needs FlashAttention 2 or 3 installed.

### Export to GGUF

After merging, convert with [llama.cpp](https://github.com/ggml-org/llama.cpp) for Ollama or LM Studio:

```bash
python convert_hf_to_gguf.py ../allam-saudi-dialect-merged --outfile allam-saudi-dialect-f16.gguf --outtype f16
./llama-quantize allam-saudi-dialect-f16.gguf allam-saudi-dialect-q8_0.gguf q8_0
```

## Evaluation

There are no results yet (see the status note above). The planned check is `03_test_inference.py --compare`, which runs the same prompts through the base model and the adapter. It covers dialect input, MSA input and no system prompt, and flags dialect markers and typical MSA phrases in each answer. This is a quick diagnostic, not a quality score. A proper evaluation would add a dialect-identification classifier and human ratings.

## Tests

```bash
pip install pytest
pytest
```

The tests cover text cleaning, the boilerplate and length filters, dialect labelling, system-prompt sampling, and that the train/val split never puts an utterance on both sides. They run without a GPU.

## Limitations

- **Scraped data:** the corpus is scraped conversational text. Some neighbouring turns come from transcripts or comment threads and do not follow each other, so expect dialect fluency, not better factual answers.
- **Dialect on both sides:** every pair has dialect on both sides. Whether the model answers in dialect when the user writes MSA is exactly what the MSA cases in `03_test_inference.py` check.
- **Small lexicon slice:** about 1.5k examples, so treat "what does this word mean" as a bonus, not a trained capability.
