"""
01_prepare_dataset.py

Turns the collected Saudi-dialect corpus (data/raw/*.json) into chat-formatted
SFT data for fine-tuning ALLaM-7B-Instruct-preview, plus a raw-text file for
optional continued pretraining.

--------------------------------------------------------------------------
What the raw schema actually is
--------------------------------------------------------------------------
Every record looks like:

  {"word": ..., "word_key": ..., "concept_id": ..., "meaning": ...,
   "msa_synonyms": [...], "dialects": [...], "local_dialects": [...],
   "examples": [...], "related_words": [...], "register": ...}

but the corpus holds TWO different kinds of record under that one schema:

1. LEXICON entries (~780). `word` is a real headword (1-3 tokens), `meaning`
   /`msa_synonyms`/`related_words` are filled in, and `examples` are usage
   sentences that contain the headword (78% of them literally do).

2. TURN entries (~60k). `word` is a whole utterance pulled out of a
   conversation, and `examples` are its NEIGHBOURING TURNS from the same
   conversation -- not usage examples. `examples` never contains the
   headword text for these (0%).

   The neighbour ordering was verified statistically over 29k records:
     - 2 examples -> [previous turn, word, next turn]
       greeting openers land in examples[0] 3.2% of the time vs 1.0% for
       `word` and 0.16% for examples[1]; questions decay 29% -> 22% -> 18%
       across the same three slots.
     - 1 example  -> [word, next turn]
       examples[0] opens with an acknowledgement ("ايوه"/"صح"/"والله"...)
       32.6% of the time vs 8.9% for `word`, i.e. it is the reply.

   That ordering is what makes real (prompt, response) pairs possible; it is
   the whole reason this script produces ~69k dialogue examples instead of
   just a pile of unpaired sentences.

--------------------------------------------------------------------------
Output (all UTF-8 JSONL in ./data)
--------------------------------------------------------------------------
  train.jsonl / val.jsonl   {"messages": [...], "meta": {...}}
  pretrain.jsonl            {"text": ...}  -- every clean dialect utterance,
                            for optional continued pretraining. Not used by
                            02_train_lora.py by default.
  stats.json                counts of what was kept/dropped and why.

The chat template is NOT applied here. 02_train_lora.py applies ALLaM's own
template (Llama-2 style: `<s> [INST] ... [/INST] answer </s>` with the system
prompt wrapped in `<<SYS>>`) via tokenizer.apply_chat_template, so this file
stays model-agnostic.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = "data"
SEED = 42
VAL_FRACTION = 0.02

# Turn pairs shorter/longer than this are dropped. The longest utterance in
# the corpus is 68 words, so the upper bound only trims transcript dumps.
MIN_WORDS = 3
MAX_WORDS = 80

# Fraction of examples that carry an explicit "answer in <dialect>" system
# prompt. The rest train the model to default to the dialect with no system
# prompt at all -- ALLaM's card states it is tuned to work without one.
SYSTEM_RATIO = 0.7

# `register` values to drop. 28 records total; --keep-registers keeps them.
DROP_REGISTERS = {"offensive", "vulgar"}

# Scraped forum/SEO boilerplate that is not dialect speech.
BOILERPLATE = re.compile(
    "الأعضاء المسجلين|يمكنهم رؤية الروابط|زيارتك الأولى|صفحة المساعدة"
    "|منقول من|القنوات الناقلة|اضغط هنا|حقوق النشر|منتدى|http|www\\."
)
TATWEEL = re.compile("ـ+")
CONTROL = re.compile("[​-‏‪-‮﻿]")
WS = re.compile(r"\s+")

SYSTEM_PROMPTS = {
    "najdi": [
        "أنت مساعد سعودي تتكلم باللهجة النجدية. رد على المستخدم بلهجة أهل نجد بشكل طبيعي وعفوي، وتجنب الفصحى إلا إذا طلبها منك.",
        "تكلم باللهجة النجدية مثل أهل الرياض ونجد، بأسلوب يومي عفوي وبدون فصحى.",
        "جاوب دايم باللهجة النجدية، واستخدم مفرداتها وتعبيراتها زي ما يتكلمون أهلها.",
    ],
    "hijazi": [
        "أنت مساعد سعودي تتكلم باللهجة الحجازية. رد على المستخدم بلهجة أهل الحجاز بشكل طبيعي وعفوي، وتجنب الفصحى إلا إذا طلبها منك.",
        "اتكلم باللهجة الحجازية زي أهل جدة ومكة والمدينة، بأسلوب يومي عفوي وبدون فصحى.",
        "جاوب دايماً باللهجة الحجازية، واستخدم مفرداتها وتعبيراتها زي ما يتكلموا أهلها.",
    ],
    "saudi": [
        "أنت مساعد سعودي تتكلم باللهجة السعودية العامية. رد بشكل طبيعي وعفوي وتجنب الفصحى إلا إذا طلبها منك.",
        "تكلم باللهجة السعودية الدارجة بأسلوب يومي عفوي، مو بالفصحى.",
    ],
}

MEANING_Q = [
    "وش معنى «{w}»؟",
    "إيش يقصدون بـ«{w}»؟",
    "وش تعني كلمة «{w}» عندكم؟",
    "أنا مو فاهم كلمة «{w}»، تشرحها لي؟",
    "سمعت كلمة «{w}»، وش معناها؟",
]
SYNONYM_Q = [
    "كلمة «{w}» وش تقابلها بالفصحى؟",
    "لو أبي أقول «{w}» بالفصحى، وش أقول؟",
    "«{w}» وش مرادفها بالعربي الفصيح؟",
]
USAGE_Q = [
    "عطني جملة فيها «{w}».",
    "كيف أستخدم «{w}» في كلامي؟",
    "حط لي «{w}» في جملة عشان أفهمها.",
]
RELATED_Q = [
    "وش الكلمات القريبة من «{w}» في اللهجة؟",
    "«{w}» وش يشبهها من الكلمات عندكم؟",
]
CONTINUE_Q = [
    "كمّل هالجملة بنفس اللهجة: {prefix}",
    "كمل لي الكلام: {prefix}",
    "أبي تكمل هالجملة على نفس الأسلوب: {prefix}",
]


def clean(text):
    """Normalise whitespace/invisibles. Deliberately does NOT strip hamza or
    ta-marbuta -- that flattening is what `word_key` is for, and training on
    it would teach the model a mangled orthography."""
    if not text:
        return ""
    text = CONTROL.sub("", str(text))
    text = TATWEEL.sub("", text)
    return WS.sub(" ", text).strip()


def norm_key(text):
    return WS.sub(" ", re.sub(r"[^\w\s]", "", text or "")).strip().lower()


def is_junk(text):
    if not text or BOILERPLATE.search(text):
        return True
    n = len(text.split())
    return n < MIN_WORDS or n > MAX_WORDS


def pick_dialect(record):
    labels = [x for x in (record.get("dialects") or []) if x]
    if not labels:
        return "saudi"
    if "najdi" in labels and "hijazi" in labels:
        return "saudi"
    for name in ("najdi", "hijazi", "saudi"):
        if name in labels:
            return name
    return "saudi"


def build(user, assistant, dialect, rng, task, source):
    messages = []
    if rng.random() < SYSTEM_RATIO:
        messages.append({"role": "system",
                         "content": rng.choice(SYSTEM_PROMPTS[dialect])})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    return {"messages": messages,
            "meta": {"task": task, "dialect": dialect, "source": source}}


def load_records():
    records = []
    for name in sorted(os.listdir(RAW_DIR)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(RAW_DIR, name), encoding="utf-8") as f:
            rows = json.load(f)
        print(f"  {name}: {len(rows)} records")
        for row in rows:
            row["_source"] = name
        records.extend(rows)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--completion-cap", type=int, default=4000,
                    help="max 'continue this sentence' examples built from "
                         "utterances that have no neighbouring turns (0 = off)")
    ap.add_argument("--keep-registers", action="store_true",
                    help="keep records marked offensive/vulgar")
    args = ap.parse_args()

    rng = random.Random(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading raw corpus...")
    records = load_records()
    print(f"Total raw records: {len(records)}")

    drop = collections.Counter()
    task_counts = collections.Counter()
    dialect_counts = collections.Counter()
    seen = set()
    grouped = []          # examples built from one source record stay together
    pretrain_texts = []
    orphans = []          # turn records with no neighbours -> completion task

    for rec in records:
        register = (rec.get("register") or "").lower()
        if not args.keep_registers and register in DROP_REGISTERS:
            drop["register"] += 1
            continue

        word = clean(rec.get("word"))
        if not word:
            drop["empty_word"] += 1
            continue
        if BOILERPLATE.search(word):
            drop["boilerplate"] += 1
            continue

        dialect = pick_dialect(rec)
        examples = [e for e in (clean(x) for x in (rec.get("examples") or [])) if e]
        meaning = clean(rec.get("meaning"))
        synonyms = [s for s in (clean(x) for x in (rec.get("msa_synonyms") or [])) if s]
        related = [s for s in (clean(x) for x in (rec.get("related_words") or [])) if s]
        built = []

        if len(word.split()) <= 3:
            # --- LEXICON entry: dictionary-style Q&A ----------------------
            usable = [e for e in examples if not is_junk(e)]
            if meaning:
                answer = meaning + (f" مثال: {usable[0]}" if usable else "")
                built.append((rng.choice(MEANING_Q).format(w=word), answer,
                              "lexicon_meaning"))
            if synonyms:
                built.append((rng.choice(SYNONYM_Q).format(w=word),
                              "تقابل بالفصحى: " + "، ".join(synonyms),
                              "lexicon_synonym"))
            if usable:
                built.append((rng.choice(USAGE_Q).format(w=word), usable[0],
                              "lexicon_usage"))
            if related:
                built.append((rng.choice(RELATED_Q).format(w=word),
                              "قريبة منها: " + "، ".join(related),
                              "lexicon_related"))
            if not built:
                drop["lexicon_no_content"] += 1
            pretrain_texts.extend(usable)
        else:
            # --- TURN entry: conversational pairs -------------------------
            pretrain_texts.append(word)
            pretrain_texts.extend(e for e in examples if not is_junk(e))

            if is_junk(word):
                drop["turn_length"] += 1
                continue

            if len(examples) >= 2:
                prev_turn, next_turn = examples[0], examples[1]
                if not is_junk(prev_turn):
                    built.append((prev_turn, word, "dialogue"))
                if not is_junk(next_turn):
                    built.append((word, next_turn, "dialogue"))
            elif len(examples) == 1:
                if not is_junk(examples[0]):
                    built.append((word, examples[0], "dialogue"))
            else:
                orphans.append((word, dialect))
                continue

            if not built:
                drop["neighbour_length"] += 1

        group, group_keys = [], set()
        for user, assistant, task in built:
            if norm_key(user) == norm_key(assistant):
                drop["echo"] += 1
                continue
            digest = hashlib.md5(
                (norm_key(user) + "|" + norm_key(assistant)).encode("utf-8")
            ).hexdigest()
            if digest in seen:
                drop["duplicate"] += 1
                continue
            seen.add(digest)
            group.append(build(user, assistant, dialect, rng, task,
                               rec["_source"]))
            group_keys.update((norm_key(user), norm_key(assistant)))
            task_counts[task] += 1
            dialect_counts[dialect] += 1
        if group:
            grouped.append((group, group_keys))

    # --- "continue this sentence" from utterances with no neighbours -------
    if args.completion_cap and orphans:
        rng.shuffle(orphans)
        made = 0
        for word, dialect in orphans:
            if made >= args.completion_cap:
                break
            tokens = word.split()
            if len(tokens) < 8:
                continue
            cut = max(3, int(len(tokens) * rng.uniform(0.35, 0.55)))
            prefix, suffix = " ".join(tokens[:cut]), " ".join(tokens[cut:])
            if len(suffix.split()) < MIN_WORDS:
                continue
            example = build(rng.choice(CONTINUE_Q).format(prefix=prefix),
                            suffix, dialect, rng, "completion", "orphan_turn")
            grouped.append(([example], {norm_key(word)}))
            task_counts["completion"] += 1
            dialect_counts[dialect] += 1
            made += 1
        drop["orphans_unused"] = len(orphans) - made

    # --- split by CONVERSATION, not by record --------------------------------
    # The corpus stores overlapping windows of the same conversation: record N
    # yields (prev -> word) and record N+1 yields (word -> next). Splitting per
    # record therefore leaks -- an utterance can be a training target in one
    # window and a val target in the next. Records are clustered here with
    # union-find over shared utterances, so a whole conversation lands on one
    # side of the split.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for _group, keys in grouped:
        keys = list(keys)
        for key in keys[1:]:
            union(keys[0], key)

    clusters = collections.defaultdict(list)
    for group, keys in grouped:
        clusters[find(next(iter(keys)))].extend(group)
    clusters = list(clusters.values())

    rng.shuffle(clusters)
    n_val = max(1, int(len(clusters) * VAL_FRACTION))
    val = [ex for c in clusters[:n_val] for ex in c]
    train = [ex for c in clusters[n_val:] for ex in c]

    def write(path, rows, key=None):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row if key is None else {key: row},
                                   ensure_ascii=False) + "\n")

    write(os.path.join(OUT_DIR, "train.jsonl"), train)
    write(os.path.join(OUT_DIR, "val.jsonl"), val)

    seen_pt, pretrain = set(), []
    for text in pretrain_texts:
        if is_junk(text):
            continue
        key = norm_key(text)
        if key in seen_pt:
            continue
        seen_pt.add(key)
        pretrain.append(text)
    write(os.path.join(OUT_DIR, "pretrain.jsonl"), pretrain, key="text")

    stats = {
        "raw_records": len(records),
        "conversation_clusters": len(clusters),
        "train_examples": len(train),
        "val_examples": len(val),
        "pretrain_lines": len(pretrain),
        "by_task": dict(task_counts),
        "by_dialect": dict(dialect_counts),
        "dropped": dict(drop),
        "system_prompt_ratio": SYSTEM_RATIO,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nSample training example:")
    print(json.dumps(train[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
