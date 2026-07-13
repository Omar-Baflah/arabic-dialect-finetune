"""
01_prepare_dataset.py

Turns the PALM dataset (UBC-NLP/palm) into dialect-conditioned chat examples
for fine-tuning. Each training example teaches the model:

    "When told to answer in dialect X (country Y), produce output in that dialect."

PALM columns: id, country, topic, language_variety, instruction, output,
              correct_answer_key, question_type

Requirements before running:
  1. huggingface-cli login   (or set HF_TOKEN env var)
  2. Visit https://huggingface.co/datasets/UBC-NLP/palm and click
     "Agree and access repository" — the dataset is gated, you must accept
     the terms once with your HF account before this script can download it.
  3. Note the license: CC BY-NC 4.0 (non-commercial). Fine for personal/
     research fine-tuning; don't ship a commercial product trained on it
     without checking the license again.

Output: train.jsonl / val.jsonl in ./data, each line:
  {"messages": [{"role": "system", "content": ...},
                {"role": "user", "content": ...},
                {"role": "assistant", "content": ...}]}
"""

import json
import os
import random
import sys

from datasets import load_dataset

# Windows console defaults to cp1252 and can't print Arabic text.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = "data"
VAL_FRACTION = 0.05
SEED = 42

# question_type == "mcq" examples include an answer key baked into `output`
# in a way that's less useful for teaching free-form dialect generation.
# Keep them if you also want the model to get better at Arabic-culture MCQs;
# drop them if you only care about open-ended dialect style.
KEEP_MCQ = False

# PALM's language_variety is only ever "MSA" or "DA" (generic) — the real
# dialect name comes from `country`, mapped here to natural Arabic phrasing.
COUNTRY_AR = {
    "Morocco": "المغرب", "Yemen": "اليمن", "Syria": "سوريا", "Palestine": "فلسطين",
    "Jordan": "الأردن", "Egypt": "مصر", "Mauritania": "موريتانيا",
    "Saudi Arabia": "السعودية", "Sudan": "السودان", "UAE": "الإمارات",
    "Tunisia": "تونس", "Qatar": "قطر", "Algeria": "الجزائر", "Kuwait": "الكويت",
    "Iraq": "العراق", "Somalia": "الصومال", "Libya": "ليبيا", "Oman": "عمان",
    "Lebanon": "لبنان", "Bahrain": "البحرين", "Djibouti": "جيبوتي",
    "Comors": "جزر القمر",
}
DIALECT_AR = {
    "Morocco": "المغربية", "Yemen": "اليمنية", "Syria": "السورية",
    "Palestine": "الفلسطينية", "Jordan": "الأردنية", "Egypt": "المصرية",
    "Mauritania": "الموريتانية", "Saudi Arabia": "السعودية", "Sudan": "السودانية",
    "UAE": "الإماراتية", "Tunisia": "التونسية", "Qatar": "القطرية",
    "Algeria": "الجزائرية", "Kuwait": "الكويتية", "Iraq": "العراقية",
    "Somalia": "الصومالية", "Libya": "الليبية", "Oman": "العمانية",
    "Lebanon": "اللبنانية", "Bahrain": "البحرينية", "Djibouti": "الجيبوتية",
    "Comors": "القمرية",
}


def build_system_prompt(country: str, language_variety: str) -> str:
    """Craft the instruction that tells the model which dialect to answer in."""
    variety = (language_variety or "").strip().upper()
    if variety == "MSA":
        return "أجب بالعربية الفصحى (اللغة العربية المعيارية الحديثة)، بأسلوب واضح وصحيح نحويًا."
    # "General" (~150 rows) has no specific country to name a dialect after.
    if not country or country == "General":
        return (
            "أجب باللهجة العربية العامية الدارجة، بأسلوب طبيعي وغير رسمي، "
            "وتجنب الفصحى إلا عند الحاجة."
        )
    dialect_ar = DIALECT_AR.get(country, country)
    country_ar = COUNTRY_AR.get(country, country)
    return (
        f"أجب باللهجة {dialect_ar} كما يتحدث بها أهل {country_ar}. "
        f"استخدم مفردات وتعبيرات هذه اللهجة بشكل طبيعي، وتجنب الفصحى إلا عند الحاجة."
    )


def to_example(row: dict) -> dict:
    system = build_system_prompt(row["country"], row["language_variety"])
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["output"]},
        ],
        # kept for your own filtering/debugging, harmless for training scripts
        # that only read "messages"
        "_meta": {
            "country": row["country"],
            "language_variety": row["language_variety"],
            "topic": row["topic"],
        },
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED)

    print("Loading UBC-NLP/palm (requires accepting the gated-dataset terms on HF first)...")
    ds = load_dataset("UBC-NLP/palm")

    rows = list(ds["train"]) + list(ds["test"])
    print(f"Total rows before filtering: {len(rows)}")

    if not KEEP_MCQ:
        rows = [r for r in rows if str(r.get("question_type", "")).lower() != "mcq"]
        print(f"Rows after dropping MCQ: {len(rows)}")

    rows = [r for r in rows if r.get("instruction") and r.get("output")]

    examples = [to_example(r) for r in rows]
    random.shuffle(examples)

    n_val = max(1, int(len(examples) * VAL_FRACTION))
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    train_path = os.path.join(OUT_DIR, "train.jsonl")
    val_path = os.path.join(OUT_DIR, "val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train_examples)} train examples -> {train_path}")
    print(f"Wrote {len(val_examples)} val examples -> {val_path}")

    # Quick sanity print
    print("\nSample example:")
    print(json.dumps(train_examples[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
