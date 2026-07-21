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

# 01_prepare_data.sh — download + tokenize all three corpora into .npy shards.
set -euo pipefail
SRC=src

# Reference distribution A (also the base model's pretraining data).
python3 src/prepare_corpus.py --corpus fineweb --min_chars 100

# Shift corpora — GPT-2 tokenizer, identical minimal length filter.
python3 $SRC/prepare_corpus.py --corpus wikipedia --min_chars 100
python3 $SRC/prepare_corpus.py --corpus code      --min_chars 100

# (Optional) re-tokenize fineweb through the unified path for identical filtering:
# python3 $SRC/prepare_corpus.py --corpus fineweb --min_chars 100

echo "[01] Data preparation complete."
