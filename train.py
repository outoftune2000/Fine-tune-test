import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from unsloth import FastLanguageModel, is_bfloat16_supported

import torch
from datasets import load_dataset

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
OUTPUT_DIR = f"{OUTPUT_BASE}/router_{stem}"
TRAINER_LOG_DIR = f"{OUTPUT_BASE}/_trainer_outputs_{stem}"

MAX_SEQ_LENGTH = 512

ROUTING_PROMPT = """System: You are an intent router. Decide whether the user prompt requires a live web search for up-to-date information. Output exactly 0 for No Search, or 1 for Search. Do not output anything else.

User: {user}
Output: {label}"""


def main() -> None:
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(TRAINER_LOG_DIR).mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(LOCAL_MODEL_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    eos = tokenizer.eos_token

    def format_prompts(examples):
        texts = [
            ROUTING_PROMPT.format(user=p, label=o) + eos
            for p, o in zip(examples["prompt"], examples["output"])
        ]
        return {"text": texts}

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    dataset = dataset.shuffle(seed=3407)
    dataset = dataset.map(format_prompts, batched=True, remove_columns=dataset.column_names)

    try:
        from trl import SFTTrainer, SFTConfig
        sft_cfg = SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            warmup_steps=5,
            num_train_epochs=5,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="paged_adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=TRAINER_LOG_DIR,
            report_to="none",
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_num_proc=2,
            packing=False,
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=sft_cfg,
        )
    except ImportError:
        from trl import SFTTrainer
        from transformers import TrainingArguments
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_num_proc=2,
            packing=False,
            args=TrainingArguments(
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                warmup_steps=5,
                num_train_epochs=5,
                learning_rate=2e-4,
                fp16=not is_bfloat16_supported(),
                bf16=is_bfloat16_supported(),
                logging_steps=1,
                optim="paged_adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="linear",
                seed=3407,
                output_dir=TRAINER_LOG_DIR,
                report_to="none",
            ),
        )

    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} | total VRAM: {gpu.total_memory / 1024**3:.2f} GB")
    print(f"Dataset: {dataset_path.name}  |  rows: {len(dataset)}  |  effective batch: 16  |  epochs: 5")

    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nLoRA adapter saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
