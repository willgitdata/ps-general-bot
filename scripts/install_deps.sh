#!/usr/bin/env bash
# Install runtime + build deps for Tyramitar (ps-general-bot).
#
# Targets:
#   - AWS p4d.24xlarge / g5 (Ubuntu, x86_64, CUDA) -> torch CUDA wheel + poke-engine from source
#   - macOS dev (Apple Silicon, MPS)               -> torch MPS wheel + poke-engine from source
#
# Creates/uses a venv at $REPO_DIR/.venv so a bare Ubuntu box (python3 without
# pip) just works, and ensures a C toolchain (for poke-engine's Rust build).
# Safely re-runnable.
#
# Usage:  bash scripts/install_deps.sh [--torch-index <pytorch-cuda-12.4>]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${PYTHON:-python3}"
TORCH_INDEX="${TORCH_INDEX:-}"   # e.g. https://download.pytorch.org/whl/cu124
VENV_DIR="$REPO_DIR/.venv"

echo "==> repo dir: $REPO_DIR"

# --- system deps: a C toolchain (needed for poke-engine) + venv support ---
if [[ "$(uname)" == "Linux" ]] && command -v apt-get >/dev/null 2>&1; then
  echo "==> apt: ensuring build-essential, curl, python3-venv, python3-pip"
  sudo apt-get update -qq
  sudo apt-get install -y -qq build-essential curl python3-venv python3-pip >/dev/null
elif [[ "$(uname)" == "Linux" ]] && command -v dnf >/dev/null 2>&1; then
  sudo dnf install -y -q gcc gcc-c++ make curl python3-pip >/dev/null
else
  echo "==> assuming C toolchain + venv already present (macOS/other)"
fi

# --- Rust (required to build poke-engine from source) ---
if ! command -v cargo >/dev/null 2>&1; then
  echo "==> installing Rust (rustup)"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --quiet
  export PATH="$HOME/.cargo/bin:$PATH"
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env" 2>/dev/null || true
else
  export PATH="$HOME/.cargo/bin:$PATH"
fi
echo "==> cargo: $(cargo --version 2>&1)"

# --- venv (isolate from bare system python) ---
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "==> creating venv at $VENV_DIR"
  "$PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PY="$VENV_DIR/bin/python"
echo "==> python: $("$PY" --version 2>&1)"

# Ensure pip is present inside the venv.
"$PY" -m pip install --upgrade pip -q

# --- torch (platform-appropriate) ---
if [[ "$(uname)" == "Darwin" ]]; then
  echo "==> torch: macOS (MPS build via default PyPI)"
  "$PY" -m pip install --upgrade "torch>=2.14.0"
else
  echo "==> torch: Linux (CUDA build)"
  # Default to the PyTorch CUDA wheelhouse; plain PyPI tops out below current CUDA torch.
  : "${TORCH_INDEX:=https://download.pytorch.org/whl/cu124}"
  echo "    index: $TORCH_INDEX"
  "$PY" -m pip install --upgrade "torch>=2.14.0" --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple
fi

# --- other runtime deps ---
"$PY" -m pip install -r requirements.txt

# --- poke-engine from source (terastallization feature for Gen 9) ---
echo "==> building poke-engine (Rust, terastallization feature)"
"$PY" -m pip install -v --force-reinstall --no-cache-dir poke-engine \
  --config-settings="build-args=--features poke-engine/terastallization --no-default-features"

echo "==> verification: imports"
"$PY" -c "
import torch, poke_env, poke_engine
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mps', getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())
print('poke_env', poke_env.__version__ if hasattr(poke_env,'__version__') else '?')
from poke_engine import State, Side, Pokemon, Move, generate_instructions
print('poke_engine import OK')
"
echo "==> install_deps.sh complete. Activate with:  source $VENV_DIR/bin/activate"
