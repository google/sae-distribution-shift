#!/usr/bin/env bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
