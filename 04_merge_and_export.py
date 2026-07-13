"""
04_merge_and_export.py

Merges the trained LoRA adapter into the base model's weights and saves a
standalone model directory (no PEFT needed to load it afterward). Do this
if you want a single set of weights you can then quantize to GGUF and run
in llama.cpp / Ollama / LM Studio — the same ecosystem your original GGUF
model already runs in.

After this script, convert to GGUF using llama.cpp (not part of this repo):

  git clone https://github.com/ggerganov/llama.cpp
  cd llama.cpp
  pip install -r requirements.txt
  python convert_hf_to_gguf.py /path/to/merged-model --outfile gemma4-arabic-dialect.gguf --outtype q8_0

Note: since the base is the new "gemma4_unified" architecture, make sure
your llama.cpp checkout is recent enough to know that architecture (same
caveat as the b9553 build note on the original GGUF model card) — an old
llama.cpp build will fail to convert or load it.
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "llmfan46/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-uncensored-heretic"
ADAPTER_DIR = "gemma4-arabic-dialect-lora"
MERGED_DIR = "gemma4-arabic-dialect-merged"


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    merged = model.merge_and_unload()  # bakes the LoRA deltas into the base weights

    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Merged full-precision model saved to {MERGED_DIR}")
    print("Next: convert to GGUF with llama.cpp's convert_hf_to_gguf.py (see docstring above).")


if __name__ == "__main__":
    main()
