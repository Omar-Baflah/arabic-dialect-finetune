"""
03_test_inference.py

Loads the base model + your trained LoRA adapter and runs a few prompts
asking for the same question answered in different Arabic dialects, so you
can eyeball whether fine-tuning actually changed the output style.
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "llmfan46/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-uncensored-heretic"
ADAPTER_DIR = "gemma4-arabic-dialect-lora"

TEST_CASES = [
    ("Egyptian", "مصر", "إيه أحسن مكان آكل فيه فول وطعمية في القاهرة؟"),
    ("Gulf/Saudi", "السعودية", "وش أحسن وقت أزور فيه الرياض؟"),
    ("Levantine", "الأردن", "شو رأيك بأكل المنسف؟"),
    ("MSA", "", "ما هي أهم معالم مدينة القاهرة؟"),
]


def build_system_prompt(dialect_name: str, country: str) -> str:
    # Mirrors 01_prepare_dataset.py's prompt phrasing so inference matches training.
    if dialect_name == "MSA":
        return "أجب بالعربية الفصحى (اللغة العربية المعيارية الحديثة)."
    return (
        f"أجب باللهجة {dialect_name} كما يتحدث بها أهل {country}. "
        f"استخدم مفردات وتعبيرات هذه اللهجة بشكل طبيعي."
    )


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    # Full-precision base here since this is inference, not training -- no
    # optimizer states or gradients to budget VRAM for.
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    for dialect_name, country, question in TEST_CASES:
        system = build_system_prompt(dialect_name, country)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(
                inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )

        response = tokenizer.decode(
            out[0][inputs.shape[-1]:], skip_special_tokens=True
        )
        print(f"\n=== {dialect_name} ===")
        print(f"Q: {question}")
        print(f"A: {response}")


if __name__ == "__main__":
    main()
