#!/usr/bin/env bash
# run_training.sh — Launch GLM-OCR SFT training on a single A100 80GB.
#
# Edit the YAML config at examples/glm_ocr/glm_ocr_full_sft_a100.yaml
# before running (specifically output_dir and freeze_* flags).
#
# Usage:
#   cd /workspace/LLaMA-Factory
#   bash examples/glm_ocr/run_training.sh

set -euo pipefail

cd /workspace/LLaMA-Factory

CONFIG="examples/glm_ocr/glm_ocr_full_sft_a100.yaml"

echo "Starting GLM-OCR training..."
echo "Config: $CONFIG"
echo "Log: /workspace/training.log"
echo "PID: /workspace/training.pid"
echo ""

OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
TOKENIZERS_PARALLELISM=false \
DISABLE_VERSION_CHECK=1 \
CUDA_VISIBLE_DEVICES=0 \
nohup llamafactory-cli train "$CONFIG" \
  > /workspace/training.log 2>&1 &

echo $! | tee /workspace/training.pid
echo ""
echo "Training launched. Monitor with:"
echo "  tail -f /workspace/training.log"
echo "  # or (handles binary garbage in log):"
echo "  watch -n 60 \"strings /workspace/training.log | grep \\\"'loss'\\\" | tail -5\""
