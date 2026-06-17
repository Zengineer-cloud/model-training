#!/usr/bin/env bash
#
# setup_wsl.sh -- one-shot environment bootstrap for mtlab.
#
# Run this INSIDE WSL2 Ubuntu-24.04 (NOT native Windows -- the ML stack does not
# support Windows Python 3.14). It creates a Python 3.12 virtualenv with uv,
# installs PyTorch with Blackwell (RTX 5070 Ti, sm_120) cu128 wheels, installs
# this package with its track1/track2/dev extras, and installs the Unsloth
# Blackwell path. It is idempotent where practical: re-running skips work that
# is already done.
#
# Usage (from the repo root, inside WSL2):
#   bash scripts/setup_wsl.sh
#
set -euo pipefail

# --- Resolve repo root (parent of this scripts/ dir) ------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "==> mtlab environment setup"
echo "    repo root: ${REPO_ROOT}"

# --- Phase 0: refuse to run anywhere but Linux/WSL2 -------------------------
echo "==> [0/6] Checking platform"
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: This script must run inside WSL2 Ubuntu-24.04 (Linux), not '$(uname -s)'." >&2
  echo "       Open a WSL2 shell first:  wsl -d Ubuntu-24.04" >&2
  exit 1
fi
echo "    platform OK: $(uname -srm)"

# --- Phase 1: ensure python3.12 is present ----------------------------------
echo "==> [1/6] Checking for python3.12"
if ! command -v python3.12 >/dev/null 2>&1; then
  echo "ERROR: python3.12 not found on PATH." >&2
  echo "       Install it on Ubuntu-24.04 with:" >&2
  echo "         sudo apt-get update" >&2
  echo "         sudo apt-get install -y python3.12 python3.12-venv python3.12-dev" >&2
  echo "       (Ubuntu-24.04 ships 3.12 by default; the -venv/-dev packages may still be needed.)" >&2
  exit 1
fi
echo "    found: $(python3.12 --version)"

# --- Phase 2: ensure uv is installed ----------------------------------------
echo "==> [2/6] Checking for uv"
if ! command -v uv >/dev/null 2>&1; then
  echo "    uv not found; installing via the official installer"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # The installer drops uv into ~/.local/bin (or ~/.cargo/bin on older versions).
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv still not on PATH after install. Add ~/.local/bin to PATH and re-run." >&2
  exit 1
fi
echo "    found: $(uv --version)"

# --- Phase 3: create the .venv (python 3.12) --------------------------------
echo "==> [3/6] Creating .venv (python 3.12)"
if [[ -d "${REPO_ROOT}/.venv" ]]; then
  echo "    .venv already exists; reusing it"
else
  uv venv --python 3.12
fi

# --- Phase 4: install PyTorch with Blackwell cu128 wheels -------------------
# VERIFIED: stable torch (>=2.7) ships Blackwell sm_120 cu128 wheels. No nightly.
echo "==> [4/6] Installing PyTorch + torchvision (cu128, Blackwell sm_120)"
uv pip install torch torchvision --torch-backend=cu128

# --- Phase 5: install mtlab with track + dev extras -------------------------
echo "==> [5/6] Installing mtlab (editable) with .[track1,track2,dev]"
uv pip install -e ".[track1,track2,dev]"

# --- Phase 6: install the Unsloth Blackwell path ----------------------------
# VERIFIED: Unsloth supports Blackwell. bitsandbytes ships cu128 wheels and works
# out of the box. triton must be >=3.3.1 for sm_120.
echo "==> [6/6] Installing Unsloth (Blackwell path)"
uv pip install unsloth unsloth_zoo bitsandbytes
uv pip install -U "triton>=3.3.1"

echo ""
echo "============================================================"
echo " Setup complete."
echo ""
echo " Next steps:"
echo "   1. Activate the venv:"
echo "        source .venv/bin/activate"
echo "   2. Verify the GPU + ML stack:"
echo "        python scripts/check_env.py"
echo "   3. Copy .env.example to .env and fill in OBSIDIAN_VAULT_PATH:"
echo "        cp .env.example .env"
echo "============================================================"
