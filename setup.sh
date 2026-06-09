#!/usr/bin/env bash
# Install training dependencies into the existing Python 3.11 venv at /games/.venv.
# Run once before train.py / export_gguf.py.
#
# Usage:  bash setup.sh
#
# Versions below are pinned to a coherent set verified to import cleanly and load
# unsloth/gemma-2-2b in 4-bit on an RTX 3060 6GB. The bleeding-edge stack (unsloth
# 2026.x + torch 2.6 + torchao 0.13+) has a transitive `torch.int1` requirement
# that only exists in torch >= 2.6, but unsloth's torch240 wheel forces torch 2.4
# down, producing an import deadlock. The spring-2025 stack below avoids it.

set -euo pipefail

# shellcheck disable=SC1091
[ -f .env ] && set -a && source .env && set +a

VENV="${VENV_DIR:-/games/.venv}"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Venv not found at $VENV. Aborting." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

PYV=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ "$PYV" != "3.11" && "$PYV" != "3.12" ]]; then
  echo "Need Python 3.11 or 3.12 in the venv, got $PYV." >&2
  exit 1
fi

# Some venvs are created without pip (e.g. via `uv venv`). Bootstrap if missing.
if ! python -m pip --version >/dev/null 2>&1; then
  python -m ensurepip --upgrade
fi

python -m pip install --upgrade pip wheel

# PyTorch 2.4.1 with CUDA 12.1 runtime libraries. Pinning to cu121 avoids the
# CPU-only wheel. Driver 595 / CUDA 13.2 on the host is forward-compatible.
pip install --index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.4.1"

# Coherent ML stack. Order matters — install unsloth's exact zoo pin first so it
# doesn't pull a newer zoo with torchao>=0.13 requirements.
pip install \
  "unsloth==2025.3.19" \
  "unsloth_zoo==2025.3.17" \
  "transformers==4.49.0" \
  "trl==0.15.2" \
  "peft==0.14.0" \
  "accelerate==1.4.0" \
  "datasets==3.3.2" \
  "bitsandbytes==0.45.3" \
  "torchao==0.7.0" \
  "xformers==0.0.28.post1" \
  "python-dotenv==1.0.1"

echo
echo "Done. Verify with:"
echo "  source $VENV/bin/activate"
echo "  python -c 'from unsloth import FastLanguageModel; print(\"ok\")'"
echo
echo "Then run:"
echo "  python train.py"
echo "  python export_gguf.py"
echo "  ollama create router -f Modelfile"
