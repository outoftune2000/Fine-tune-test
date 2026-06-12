# Search-router fine-tune for `unsloth/gemma-2-2b`

LoRA fine-tune that turns Gemma-2-2B into a strict binary classifier:
`0` = answer from model knowledge, `1` = needs a live web search.

## Files

| File              | Purpose                                                                 |
|-------------------|-------------------------------------------------------------------------|
| `dataset.jsonl`   | 266 training examples (146 / 120).                                      |
| `dataset_large.jsonl` | 672 balanced examples (336 / 336).                                |
| `dataset_example.jsonl` | Small example showing the expected JSONL format.                 |
| `train.py`        | LoRA SFT on the 4-bit base. Reads `TRAIN_DATASET` from `.env`.         |
| `export_gguf.py`  | Merges the adapter and exports timestamped GGUF + auto-Modelfile.       |
| `eval.py`         | Unified eval: runs sanity + ambiguous checks on the trained adapter.    |
| `Modelfile`       | Reference template. Auto-generated Modelfile written by export_gguf.py.  |
| `setup.sh`        | Installs torch / unsloth / trl / etc. into the venv.                    |
| `sanity_check.py` | Standalone 50-case held-out eval (also covered by eval.py).             |
| `ambiguous_check.py` | Standalone 31-case boundary probe (also covered by eval.py).        |

## Configuration (`.env`)

All paths are configurable via environment variables. Copy `.env.example` to
`.env` and adjust:

```bash
cp .env.example .env
# then edit .env to match your machine
```

| Variable          | Default                      | Description                                         |
|-------------------|------------------------------|-----------------------------------------------------|
| `VENV_DIR`        | `/games/.venv`               | Python virtual environment                          |
| `BASE_MODEL_DIR`  | `/games/gemma-2-2b-router`   | 4-bit base model directory                          |
| `OUTPUT_BASE_DIR` | `/games/finetuned_model`     | Parent dir for all training outputs                 |
| `TRAIN_DATASET`   | `dataset.jsonl`              | Dataset filename (relative to project) or full path |

Output subdirectories are derived from the dataset stem (filename without extension).
For example, `TRAIN_DATASET=dataset_large.jsonl` produces:
`$OUTPUT_BASE_DIR/router_dataset_large/`, `$OUTPUT_BASE_DIR/router_gguf_dataset_large/`,
`$OUTPUT_BASE_DIR/_trainer_outputs_dataset_large/`.

## Run order

```bash
bash setup.sh                        # one time — installs deps
source .env                          # export vars
python train.py                      # ~15-30 min on RTX 3060 6GB
python export_gguf.py                # ~5-10 min, builds llama.cpp the first time
python eval.py                       # evaluate the trained adapter

# Find the auto-generated Modelfile path from export output, then:
ollama create router -f /path/to/auto/generated/Modelfile
ollama run router "What is the current price of Bitcoin?"   # expect: 1
ollama run router "What is the capital of France?"          # expect: 0
```

To compare two trained adapters side-by-side, set `COMPARE_DATASET`:
```bash
COMPARE_DATASET=dataset_large.jsonl python eval.py
```

## Caveats worth knowing

- **Gemma-2 GGUF quirk.** Gemma-2 uses `attn_logit_softcapping`, which older versions of llama.cpp and Ollama mishandled. Unsloth's exporter writes the correct flag, but if outputs look garbled, update Ollama (`>= 0.3.x`) and try again.
- **The label is one token.** `0` and `1` each tokenize to a single token under Gemma's vocabulary, so `num_predict 2` in the Modelfile is enough headroom for the token + EOS without letting the model ramble.
- **6 GB VRAM is tight.** If `train.py` OOMs, drop `gradient_accumulation_steps` to 8 (smaller effective batch) before touching `r` or sequence length.

## Smoke test before training

```bash
source .env
python -c "from unsloth import FastLanguageModel; \
m,t = FastLanguageModel.from_pretrained('$BASE_MODEL_DIR', max_seq_length=512, load_in_4bit=True); \
print('loaded ok')"
```

If that prints `loaded ok` without an OOM, training will fit.
