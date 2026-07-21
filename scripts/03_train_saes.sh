#!/usr/bin/env bash
# 03_train_saes.sh — train Top-K SAEs for every (layer, distribution).
# Reference dist A: two seeds (0 = dictionary, 1 = ceiling/seed-control).
# Each shift: single seed. Writes checkpoints/sae_gpt_<layer>_<disttag>_seed<n>_<step>.pt
#   disttag = distA          for the reference
#   disttag = dist_<shift>   for a shift (dist_wikipedia | dist_code)
set -euo pipefail
SRC=src

LAYERS=("layer_3_point_C" "layer_6_point_C" "layer_9_point_C")

for L in "${LAYERS[@]}"; do
  # Reference distribution A: two seeds.
  python3 $SRC/train_sae_gpt.py --dist A --layer "$L" --seed 0
  python3 $SRC/train_sae_gpt.py --dist A --layer "$L" --seed 1
  # Shift distributions: single seed each.
  python3 $SRC/train_sae_gpt.py --dist B --shift wikipedia --layer "$L" --seed 0
  python3 $SRC/train_sae_gpt.py --dist B --shift code      --layer "$L" --seed 0
done

echo "[03] SAE training complete."
