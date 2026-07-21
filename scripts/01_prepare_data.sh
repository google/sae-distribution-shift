#!/usr/bin/env bash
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
