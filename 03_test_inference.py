"""
03_test_inference.py

Loads ALLaM-7B-Instruct-preview with the trained LoRA adapter and runs a
fixed prompt set, so you can eyeball whether the fine-tune actually moved the
output into Najdi/Hijazi instead of MSA.

Use --compare to run every prompt through the untuned base model as well.
That side-by-side is the only honest way to tell "the model learned the
dialect" from "the model always talked like this".

    python 03_test_inference.py                 # adapter only
    python 03_test_inference.py --compare       # base vs adapter
    python 03_test_inference.py --no-system     # does it default to dialect
                                                # with no system prompt at all?
"""

import argparse
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_MODEL = "humain-ai/ALLaM-7B-Instruct-preview"
ADAPTER_DIR = "allam-saudi-dialect-lora"

SYSTEM_NAJDI = ("أنت مساعد سعودي تتكلم باللهجة النجدية. رد على المستخدم بلهجة "
                "أهل نجد بشكل طبيعي وعفوي، وتجنب الفصحى إلا إذا طلبها منك.")
SYSTEM_HIJAZI = ("أنت مساعد سعودي تتكلم باللهجة الحجازية. رد على المستخدم بلهجة "
                 "أهل الحجاز بشكل طبيعي وعفوي، وتجنب الفصحى إلا إذا طلبها منك.")

# (label, system prompt, question). The MSA-input cases matter most: the
# training data has dialect on BOTH sides of every pair, so the real question
# is whether the dialect still comes out when the user writes formally.
TEST_CASES = [
    ("najdi / dialect input", SYSTEM_NAJDI,
     "وش سالفة الدوام الجديد؟ وش رايك فيه؟"),
    ("najdi / MSA input", SYSTEM_NAJDI,
     "ما هي أفضل الأوقات لزيارة مدينة الرياض؟"),
    ("najdi / everyday", SYSTEM_NAJDI,
     "أبي أطبخ شي سريع اليوم، وش تنصحني؟"),
    ("hijazi / dialect input", SYSTEM_HIJAZI,
     "إيش رايك في زحمة جدة هالأيام؟"),
    ("hijazi / MSA input", SYSTEM_HIJAZI,
     "كيف يمكنني تنظيم وقتي بشكل أفضل خلال الأسبوع؟"),
    ("no system prompt", "",
     "وش أسوي في نهاية الأسبوع بالرياض؟"),
]

# Diagnostic only -- never sent to the model. A crude "did it actually use
# dialect words" check, not a quality score.
MARKERS = {
    "najdi": ["وش", "ليش", "الحين", "أبي", "ابي", "أبغى", "زين", "ترى", "عاد",
              "مره", "مرة", "كذا", "مو", "هالـ", "يمديك", "وايد", "شلون"],
    "hijazi": ["إيش", "ايش", "دحين", "برضو", "كويس", "معليش", "عشان", "لسه",
               "زي", "خلاص", "طيب", "أبغى", "ابغى", "كدا"],
}
MSA_TELLS = ["يمكنك", "ينبغي", "لذلك", "بالإضافة إلى ذلك", "من الأفضل",
             "يُعد", "تُعتبر", "حيث أن", "علاوة على"]


def load_model(adapter, four_bit):
    quantization_config = None
    if four_bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def generate(model, tokenizer, system, question, max_new_tokens):
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": question})
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:],
                            skip_special_tokens=True).strip()


def report(text, label):
    dialect = "hijazi" if "hijazi" in label else "najdi"
    found = [m for m in MARKERS[dialect] if m in text]
    msa = [m for m in MSA_TELLS if m in text]
    bits = []
    bits.append(f"dialect markers: {', '.join(found)}" if found
                else "dialect markers: NONE")
    if msa:
        bits.append(f"MSA tells: {', '.join(msa)}")
    print(f"    [{' | '.join(bits)}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER_DIR)
    ap.add_argument("--compare", action="store_true",
                    help="also run the untuned base model on every prompt")
    ap.add_argument("--no-system", action="store_true",
                    help="drop all system prompts")
    ap.add_argument("--4bit", dest="four_bit", action="store_true",
                    help="load in 4-bit (needed under ~18GB VRAM)")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token

    print(f"Loading {BASE_MODEL} + {args.adapter} ...")
    tuned = load_model(args.adapter, args.four_bit)
    base = load_model(None, args.four_bit) if args.compare else None

    for label, system, question in TEST_CASES:
        if args.no_system:
            system = ""
        print(f"\n{'=' * 70}\n{label}\nQ: {question}")
        if base is not None:
            print("\n  BASE:")
            text = generate(base, tokenizer, system, question,
                            args.max_new_tokens)
            print(f"    {text}")
            report(text, label)
        print("\n  TUNED:")
        text = generate(tuned, tokenizer, system, question,
                        args.max_new_tokens)
        print(f"    {text}")
        report(text, label)


if __name__ == "__main__":
    main()
