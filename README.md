# ALLaM-7B Saudi-dialect fine-tune

Fine-tunes [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview)
with LoRA so it answers in Najdi/Hijazi Saudi dialect instead of MSA.

Base model: LlamaForCausalLM, 7B params, vocab 64000, 4096 context, bf16,
Apache-2.0. Llama-2-style chat template
(`<s> [INST] ... [/INST] answer </s>`, system prompt inside `<<SYS>>`).

## Pipeline

```bash
pip install -r requirements.txt

python 01_prepare_dataset.py      # data/raw/*.json  ->  train/val/pretrain jsonl
python 02_train_lora.py           # LoRA fine-tune  -> allam-saudi-dialect-lora/
python 03_test_inference.py --compare   # base vs tuned, side by side
python 04_merge_and_export.py     # merged weights for GGUF/Ollama
```

## The data

`data/raw/` holds the collected corpus (62,564 records, one schema, two
different kinds of record inside it):

| kind | count | what `word` is | what `examples` is |
|---|---|---|---|
| lexicon | ~780 | a headword (1-3 tokens) | usage sentences containing it |
| turn | ~60k | one utterance from a conversation | the **neighbouring turns** of that conversation |

The second row is the important one, and it is not documented anywhere in the
schema — `examples` on those records is not "examples of the word", it is the
turn before and the turn after. Verified statistically over 29k records:

* 2 examples → `[previous turn, word, next turn]`. Greeting openers appear in
  `examples[0]` 3.2% of the time vs 1.0% for `word` and 0.16% for
  `examples[1]`; questions decay 29% → 22% → 18% across those three slots.
* 1 example → `[word, next turn]`. `examples[0]` opens with an
  acknowledgement (ايوه / صح / والله …) 32.6% of the time vs 8.9% for `word`.

That ordering is what turns a pile of sentences into real (prompt, response)
pairs, and it is why `01_prepare_dataset.py` yields ~57k dialogue examples
rather than an unsupervised text dump.

### What comes out

`python 01_prepare_dataset.py` → **62,226 chat examples** (60,889 train /
1,337 val), plus `data/pretrain.jsonl` (71,480 unique raw utterances, for
optional continued pretraining — not used by `02_train_lora.py`).

| task | count |
|---|---|
| `dialogue` (turn → next turn) | 56,680 |
| `completion` (finish this sentence in dialect) | 4,000 |
| `lexicon_usage` / `lexicon_meaning` / `lexicon_synonym` / `lexicon_related` | 1,546 |

By dialect: najdi 40,429 · hijazi 21,267 · saudi (both/unlabelled) 530.

Dropped: 12,429 duplicate pairs (consecutive records overlap on shared turns),
17,431 utterances with no neighbours beyond the completion cap, 172 forum/SEO
boilerplate lines, 28 records marked `offensive`/`vulgar` (`--keep-registers`
to keep them), 13 too-short/too-long neighbours.

The 62,564 records are really only **9,377 distinct conversations** stored as
overlapping windows, so train/val is split by conversation (union-find over
shared utterances), not by record. Splitting per record leaked badly: 42% of
val answers also appeared as training targets in the neighbouring window. After
clustering, 0% of val utterances appear anywhere in train.

70% of examples carry an explicit "answer in <dialect>" system prompt; the
other 30% have none, so the model also learns to default to the dialect
(ALLaM's card states it is tuned to work without a system prompt).

Cleaning deliberately keeps hamza and ta-marbuta as written in `word` — the
flattened `word_key` field is a search key, and training on it would teach a
mangled orthography.

### Known limits of this corpus

* It is scraped conversational text. Some "conversations" are YouTube
  transcripts or comment threads where the neighbouring turn is a non-sequitur,
  so a fraction of the pairs are semantically unrelated even though both sides
  are genuine dialect. That is fine for a style fine-tune, and bad for teaching
  factual answering — expect dialect fluency, not better knowledge.
* Both sides of every pair are dialect. Whether the model answers in dialect
  when the *user* writes MSA is the thing to check after training; that is what
  the `/ MSA input` cases in `03_test_inference.py` are for.
* The lexicon slice is small (~1.5k examples), so treat "what does X mean"
  behaviour as a bonus, not a trained capability.

## Training

Loss is computed on the assistant turn only. ALLaM's chat template has no
`{% generation %}` markers, so TRL's `assistant_only_loss=True` cannot work;
`02_train_lora.py` instead converts each example to TRL's conversational
prompt-completion format, where TRL masks the prompt automatically. Verified:
the templated prompt is an exact token-level prefix of the full sequence, and
the supervised span is exactly the answer plus `</s>`.

Defaults: LoRA r=32 / alpha=64 / dropout=0.05 on all attention and MLP
projections, lr 1e-4 cosine, 2 epochs, `max_length=256` (longest example in
the whole dataset is 242 tokens, so nothing is truncated).

Precision and batch size are picked from the GPU at startup:

| VRAM | mode | batch × accum |
|---|---|---|
| ≥70 GB (A100 80GB) | bf16 LoRA | 64 × 1 |
| ≥38 GB (A100 40GB) | bf16 LoRA | 32 × 2 |
| < 24 GB | 4-bit QLoRA | 8 × 8 |

Override with `--4bit`, `--bf16`, `--batch-size`, `--grad-accum`. Run
`--max-train 500` first as a smoke test; it prints the first fully-templated
sequence and the exact tokens the loss is computed on before training starts.

`--packing` is faster but pulls in TRL's padding-free attention, which needs
FlashAttention 2/3 installed.

## Files

| file | purpose |
|---|---|
| `01_prepare_dataset.py` | raw corpus → `data/train.jsonl`, `val.jsonl`, `pretrain.jsonl`, `stats.json` |
| `02_train_lora.py` | LoRA fine-tune → `allam-saudi-dialect-lora/` |
| `03_test_inference.py` | fixed prompt set, dialect-marker check, `--compare` against the untuned base |
| `04_merge_and_export.py` | merge adapter → `allam-saudi-dialect-merged/`, GGUF instructions |
