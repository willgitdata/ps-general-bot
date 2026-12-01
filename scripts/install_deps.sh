#!/usr/bin/env bash
# Install runtime + build deps for ps-general-bot.
#
# Targets:
#   - AWS p4d.24xlarge (Ubuntu, x86_64, CUDA)  -> torch CUDA wheel + poke-engine from source
#   - macOS dev (Apple Silicon, MPS)           -> torch MPS wheel + poke-engine from source
#
# Usage:  bash scripts/install_deps.sh [--torch-index <pytorch-cuda-12.4>]
set -euo pipefail

PY="${PYTHON:-python3}"
TORCH_INDEX="${TORCH_INDEX:-}"   # e.g. https://download.pytorch.org/whl/cu124

echo "==> Python: $("$PY" --version 2>&1)"

# --- Rust (required to build poke-engine from source) ---
if ! command -v cargo >/dev/null 2>&1; then
  echo "==> installing Rust (rustup)"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --quiet
  export PATH="$HOME/.cargo/bin:$PATH"
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env" 2>/dev/null || true
fi
echo "==> cargo: $(cargo --version 2>&1)"

# --- torch (platform-appropriate) ---
# On Linux/x86 with CUDA, install the CUDA wheel. If TORCH_INDEX is unset we
# default to the latest stable (which bundles CUDA deps) unless the OS is mac.
if [[ "$(uname)" == "Darwin" ]]; then
  echo "==> torch: macOS (MPS build via default PyPI)"
  "$PY" -m pip install --upgrade "torch>=2.15.0"
else
  echo "==> torch: Linux (CUDA build)"
  if [[ -n "$TORCH_INDEX" ]]; then
    "$PY" -m pip install --upgrade "torch>=2.15.0" --index-url "$TORCH_INDEX"
  else
    "$PY" -m pip install --upgrade "torch>=2.15.0"
  fi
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
echo "==> install_deps.sh complete"
