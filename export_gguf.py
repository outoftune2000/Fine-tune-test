import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from unsloth import FastLanguageModel

LOCAL_MODEL_DIR = os.getenv("BASE_MODEL_DIR", "/games/gemma-2-2b-router")
if not Path(LOCAL_MODEL_DIR).exists():
    raise FileNotFoundError(
        f"Base model not found at {LOCAL_MODEL_DIR}. "
        f"Set BASE_MODEL_DIR in .env or download unsloth/gemma-2-2b to that path."
    )

TRAIN_DATASET = os.getenv("TRAIN_DATASET", "dataset.jsonl")
dataset_path = Path(TRAIN_DATASET)
if not dataset_path.is_absolute():
    dataset_path = Path(__file__).parent / TRAIN_DATASET
if not dataset_path.exists():
    raise FileNotFoundError(f"Training dataset not found at {dataset_path}")

stem = dataset_path.stem
OUTPUT_BASE = os.getenv("OUTPUT_BASE_DIR", "/games/finetuned_model")
ADAPTER_DIR = f"{OUTPUT_BASE}/router_{stem}"
GGUF_OUT_DIR = f"{OUTPUT_BASE}/router_gguf_{stem}"

if not Path(ADAPTER_DIR).exists():
    raise FileNotFoundError(
        f"LoRA adapter not found at {ADAPTER_DIR}. "
        f"Run train.py with TRAIN_DATASET={TRAIN_DATASET} first."
    )

MAX_SEQ_LENGTH = 512
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")


def main() -> None:
    Path(GGUF_OUT_DIR).mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(LOCAL_MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    for quant in ("q4_k_m", "q8_0"):
        print(f"\n=== Exporting {quant} ===")
        model.save_pretrained_gguf(
            GGUF_OUT_DIR,
            tokenizer,
            quantization_method=quant,
            maximum_memory_usage=0.4,
        )

    old_q4 = Path(GGUF_OUT_DIR) / f"unsloth.Q4_K_M.gguf"
    old_q8 = Path(GGUF_OUT_DIR) / f"unsloth.Q8_0.gguf"
    new_q4 = Path(GGUF_OUT_DIR) / f"router_{stem}_{TIMESTAMP}_Q4_K_M.gguf"
    new_q8 = Path(GGUF_OUT_DIR) / f"router_{stem}_{TIMESTAMP}_Q8_0.gguf"
    if old_q4.exists():
        old_q4.rename(new_q4)
    if old_q8.exists():
        old_q8.rename(new_q8)

    template = (
        '"""System: You are an intent router. Decide whether the user prompt '
        'requires a live web search for up-to-date information. Output exactly '
        '0 for No Search, or 1 for Search. Do not output anything else.\n\n'
        'User: {{ .Prompt }}\n'
        'Output: """'
    )
    modelfile = (
        f"# Auto-generated Modelfile for {stem} ({TIMESTAMP})\n"
        f"# Build:  ollama create router -f {GGUF_OUT_DIR}/Modelfile\n"
        f"# Run:    ollama run router \"What is the current price of Bitcoin?\"\n"
        f"\n"
        f"FROM {new_q4}\n"
        f"\n"
        f"TEMPLATE {template}\n"
        f"\n"
        f"PARAMETER temperature 0\n"
        f"PARAMETER top_p 1\n"
        f"PARAMETER num_predict 2\n"
        f"PARAMETER stop \"\\n\"\n"
        f"PARAMETER stop \"User:\"\n"
        f"PARAMETER stop \"System:\"\n"
    )
    (Path(GGUF_OUT_DIR) / "Modelfile").write_text(modelfile)

    print(f"\nGGUF files written to: {GGUF_OUT_DIR}")
    print(f"  {new_q4.name}")
    print(f"  {new_q8.name}")
    print(f"  Modelfile")
    print(f"\nTo deploy:")
    print(f"  ollama create router -f {GGUF_OUT_DIR}/Modelfile")


if __name__ == "__main__":
    main()
