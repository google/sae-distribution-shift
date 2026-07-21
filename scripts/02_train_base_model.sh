#!/usr/bin/env bash
# 02_train_base_model.sh — pretrain the 124M GPT-2 base model on FineWeb-Edu.
# One epoch (~19,073 steps at 524,288 tokens/step). The final-step checkpoint is
# the frozen base model used everywhere downstream.
set -euo pipefail
SRC=src

python3 $SRC/gpt_train.py

# IMPORTANT: model_gpt.load_gpt() loads "model_19072.pt" from the working dir.
# Copy/symlink your final checkpoint to that name (or edit model_gpt.py):
#   cp <your_final_checkpoint>.pt model_19072.pt

# Optional sanity check (~30.3% expected):
# python3 $SRC/hellaswag.py

echo "[02] Base model pretraining complete."
