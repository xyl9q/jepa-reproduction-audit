#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export JEPA_AUDIT_ROOT="${JEPA_AUDIT_ROOT:-/root/autodl-tmp/jepa-audit-runtime}"
VENV_DIR="$JEPA_AUDIT_ROOT/.venv"
export HF_HOME="${HF_HOME:-$JEPA_AUDIT_ROOT/cache/huggingface}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export TORCH_HOME="${TORCH_HOME:-$JEPA_AUDIT_ROOT/cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$JEPA_AUDIT_ROOT/cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$JEPA_AUDIT_ROOT/cache/pip}"

mkdir -p "$JEPA_AUDIT_ROOT"
python3 -m venv --system-site-packages "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel setuptools
"$VENV_DIR/bin/python" -m pip install "huggingface_hub>=0.36,<2" PyYAML
"$VENV_DIR/bin/python" "$PROJECT_DIR/scripts/prepare_upstream.py" --root "$JEPA_AUDIT_ROOT"
"$VENV_DIR/bin/python" -m pip install -r "$JEPA_AUDIT_ROOT/upstream/SADL/requirements.txt"
"$VENV_DIR/bin/python" "$PROJECT_DIR/scripts/doctor.py" --root "$JEPA_AUDIT_ROOT"

echo
echo "Setup complete. Activate with:"
echo "  source '$VENV_DIR/bin/activate'"
echo "  export JEPA_AUDIT_ROOT='$JEPA_AUDIT_ROOT'"
echo "Runtime scripts route Hugging Face and Torch caches to the data disk automatically."

