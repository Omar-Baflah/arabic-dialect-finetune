"""Build chat-formatted SFT data from the raw Saudi-dialect corpus.

Reads data/raw/*.json and writes to data/:
  train.jsonl, val.jsonl   {"messages": [...], "meta": {...}}
  pretrain.jsonl           {"text": ...} unique clean utterances (optional, unused by training)
  stats.json               counts of what was kept and dropped

The corpus mixes two record types under one schema:
  - lexicon entries: `word` is a headword; meaning/synonyms/examples become Q&A pairs.
  - turn entries: `word` is an utterance and `examples` are its neighbouring turns
    ([previous, next] with two examples, [next] with one), which gives real
    prompt/response pairs. See the README for how the ordering was checked.

No chat template is applied here; 02_train_lora.py uses the model's own template.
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
CONTROL = re.compile("[​-‏‪-‮﻿]")  # zero-width and bidi marks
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


def split_by_conversation(grouped, rng, val_fraction):
    """Split (examples, utterance_keys) groups into train/val by conversation.

    The corpus stores overlapping windows of one conversation, so an utterance
    can be the target in one record and the prompt in the next. Groups that
    share any utterance are merged with union-find, and whole clusters go to
    one side, so no utterance appears in both train and val.
    Returns (train, val, number_of_clusters).
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _group, keys in grouped:
        keys = list(keys)
        for key in keys[1:]:
            ra, rb = find(keys[0]), find(key)
            if ra != rb:
                parent[ra] = rb

    clusters = collections.defaultdict(list)
    for group, keys in grouped:
        clusters[find(next(iter(keys)))].extend(group)
    clusters = list(clusters.values())

    rng.shuffle(clusters)
    n_val = max(1, int(len(clusters) * val_fraction))
    val = [ex for c in clusters[:n_val] for ex in c]
    train = [ex for c in clusters[n_val:] for ex in c]
    return train, val, len(clusters)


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

    train, val, n_clusters = split_by_conversation(grouped, rng, VAL_FRACTION)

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
        "conversation_clusters": n_clusters,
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
