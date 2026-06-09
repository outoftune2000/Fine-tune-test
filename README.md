# Search-router fine-tune for `unsloth/gemma-2-2b`

LoRA fine-tune that turns Gemma-2-2B into a strict binary classifier:
`0` = answer from model knowledge, `1` = needs a live web search.

## Files

| File              | Purpose                                                                 |
|-------------------|-------------------------------------------------------------------------|
| `dataset.jsonl`   | 156 balanced training examples (78 / 78).                               |
| `train.py`        | LoRA SFT on the 4-bit base. Writes adapter to `/games/finetuned_model/router_lora`. |
| `export_gguf.py`  | Merges the adapter and exports Q4_K_M + Q8_0 GGUF for Ollama.           |
| `Modelfile`       | Ollama Modelfile mirroring the training prompt. Deterministic decoding. |
| `setup.sh`        | Installs torch / unsloth / trl / etc. into the existing `/games/.venv`. |

## Paths it touches

- **Base model (read):** `/games/gemma-2-2b-router/` — `unsloth/gemma-2-2b`, pre-quantized 4-bit.
- **Adapter (write):** `/games/finetuned_model/router_lora/`
- **GGUF (write):**    `/games/finetuned_model/router_gguf/`
- **Trainer logs:**    `/games/finetuned_model/_trainer_outputs/`

## Run order

```bash
bash setup.sh                        # one time — installs deps into /games/.venv
source /games/.venv/bin/activate
python train.py                      # ~15-30 min on RTX 3060 6GB
python export_gguf.py                # ~5-10 min, builds llama.cpp the first time
ollama create router -f Modelfile
ollama run router "What is the current price of Bitcoin?"   # expect: 1
ollama run router "What is the capital of France?"          # expect: 0
```

## Why the script differs from what the LLM gave you

- **Model path is absolute** (`/games/gemma-2-2b-router`) — the relative `./gemma-2-2b-router` only worked if you ran from the parent directory.
- **`use_gradient_checkpointing = "unsloth"`** (the string, not `True`). Unsloth's custom checkpointing path saves ~30% more activation memory — meaningful on a 6 GB card.
- **`num_train_epochs = 3`** instead of `max_steps = 60`. Step count should scale with dataset size, not be a fixed constant.
- **SFTConfig** (newer `trl`) with `TrainingArguments` fallback — `dataset_text_field` and `max_seq_length` moved out of `TrainingArguments` in trl ≥ 0.12.
- **Python 3.11**, not 3.14. PyTorch / bitsandbytes / Unsloth do not ship wheels for 3.14. Your `/games/.venv` already runs 3.11.15, so `setup.sh` reuses it.

## Caveats worth knowing

- **Gemma-2 GGUF quirk.** Gemma-2 uses `attn_logit_softcapping`, which older versions of llama.cpp and Ollama mishandled. Unsloth's exporter writes the correct flag, but if outputs look garbled, update Ollama (`>= 0.3.x`) and try again.
- **The label is one token.** `0` and `1` each tokenize to a single token under Gemma's vocabulary, so `num_predict 2` in the Modelfile is enough headroom for the token + EOS without letting the model ramble.
- **6 GB VRAM is tight.** If `train.py` OOMs, drop `gradient_accumulation_steps` to 8 (smaller effective batch) before touching `r` or sequence length.
- **156 examples is a starter set.** Good enough to teach the format and the obvious cases. For production use, expect to expand it — especially with ambiguous prompts ("recipe for carbonara" vs "is the carbonara recipe trending right now").

## Smoke test before training

```bash
source /games/.venv/bin/activate
python -c "from unsloth import FastLanguageModel; \
m,t = FastLanguageModel.from_pretrained('/games/gemma-2-2b-router', max_seq_length=512, load_in_4bit=True); \
print('loaded ok')"
```

If that prints `loaded ok` without an OOM, training will fit.
