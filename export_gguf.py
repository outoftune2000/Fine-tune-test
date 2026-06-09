"""
Reload base model + trained LoRA adapter, merge, and export GGUF for Ollama / llama.cpp.

Outputs:
  /games/finetuned_model/router_gguf/<name>-Q4_K_M.gguf
  /games/finetuned_model/router_gguf/<name>-Q8_0.gguf

Note: gemma-2 GGUF conversion historically had issues with attn_logit_softcapping.
Unsloth's save_pretrained_gguf handles this, but very old llama.cpp / Ollama builds
may misbehave. If outputs look wrong, update Ollama/llama.cpp to the latest version.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from unsloth import FastLanguageModel

LOCAL_MODEL_DIR = os.getenv("BASE_MODEL_DIR", "/games/gemma-2-2b-router")
OUTPUT_BASE = os.getenv("OUTPUT_BASE_DIR", "/games/finetuned_model")
ADAPTER_DIR = f"{OUTPUT_BASE}/router_lora"
GGUF_OUT_DIR = f"{OUTPUT_BASE}/router_gguf"

MAX_SEQ_LENGTH = 512


def main() -> None:
    Path(GGUF_OUT_DIR).mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=LOCAL_MODEL_DIR,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    # Re-attach the adapter we trained
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    # Unsloth's GGUF export merges + converts via llama.cpp under the hood.
    # On a 6 GB card the merged 16-bit model doesn't fit alongside the
    # dequantization buffers — cap GPU usage so the merge spills to system RAM.
    for quant in ("q4_k_m", "q8_0"):
        print(f"\n=== Exporting {quant} ===")
        model.save_pretrained_gguf(
            GGUF_OUT_DIR,
            tokenizer,
            quantization_method=quant,
            maximum_memory_usage=0.4,
        )

    print(f"\nGGUF files written to: {GGUF_OUT_DIR}")


if __name__ == "__main__":
    main()

