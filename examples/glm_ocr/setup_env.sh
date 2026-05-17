#!/usr/bin/env bash
# setup_env.sh — Run this ONCE after cloning/setting up the environment.
# Applies the two bug-fix patches required for GLM-OCR training with
# LLaMA-Factory on transformers 5.6.0 + flash-attn 2.8.x.
#
# Usage:
#   cd /workspace/LLaMA-Factory
#   bash examples/glm_ocr/setup_env.sh

set -euo pipefail

echo "=== GLM-OCR environment setup ==="

# ──────────────────────────────────────────────
# 1. Patch transformers flash_attention.py
#    Bug: s_aux=None crashes with AttributeError('NoneType has no attr .to')
#    Affects: transformers 5.6.0 with flash-attn 2.8.x
# ──────────────────────────────────────────────
FLASH_ATTN_FILE=$(python3 -c "
import importlib.util, os
spec = importlib.util.find_spec('transformers')
base = os.path.dirname(spec.origin)
print(os.path.join(base, 'integrations', 'flash_attention.py'))
")

if [[ ! -f "$FLASH_ATTN_FILE" ]]; then
  echo "ERROR: Could not find transformers flash_attention.py at: $FLASH_ATTN_FILE"
  exit 1
fi

if grep -q "s_aux=s_aux.to(query.dtype) if s_aux is not None else None" "$FLASH_ATTN_FILE"; then
  echo "[SKIP] flash_attention.py already patched."
else
  echo "Patching: $FLASH_ATTN_FILE"
  sed -i \
    's/s_aux=s_aux\.to(query\.dtype),/s_aux=s_aux.to(query.dtype) if s_aux is not None else None,/g' \
    "$FLASH_ATTN_FILE"
  # Verify
  if grep -q "s_aux=s_aux.to(query.dtype) if s_aux is not None else None" "$FLASH_ATTN_FILE"; then
    echo "[OK] flash_attention.py patched successfully."
  else
    echo "ERROR: Patch failed — please apply manually."
    echo "  File: $FLASH_ATTN_FILE"
    echo "  Find:    s_aux=s_aux.to(query.dtype),"
    echo "  Replace: s_aux=s_aux.to(query.dtype) if s_aux is not None else None,"
    exit 1
  fi
fi

# ──────────────────────────────────────────────
# 2. Verify mm_plugin.py cache patch is present
#    (already committed in this repo; just verify)
# ──────────────────────────────────────────────
MM_PLUGIN="src/llamafactory/data/mm_plugin.py"
if grep -q "_IMAGE_GRID_THW_CACHE" "$MM_PLUGIN"; then
  echo "[OK] mm_plugin.py image_grid_thw cache patch is present."
else
  echo "WARNING: mm_plugin.py cache patch not found — tokenization will be slow (~3h vs ~3min)."
  echo "         Make sure you cloned the correct fork."
fi

# ──────────────────────────────────────────────
# 3. Install LLaMA-Factory in editable mode
# ──────────────────────────────────────────────
echo "Installing LLaMA-Factory..."
pip install -e ".[torch,metrics,vllm,liger-kernel]" --quiet
echo "[OK] LLaMA-Factory installed."

echo ""
echo "=== Setup complete. ==="
echo "Next: prepare your dataset and images, then run:"
echo "  bash examples/glm_ocr/run_training.sh"
