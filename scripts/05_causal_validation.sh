#!/usr/bin/env bash
# 05_causal_validation.sh — single-feature ablation + output-KL on both
# distributions. Paper settings: --n_each 100 --n_batches 60.
# Writes causal_gpt_<L>_<S>.pt (fixed name inside causal_validation.py).
set -euo pipefail
SRC=src
CK=checkpoints
mkdir -p logs

LAYERS=("layer_3_point_C" "layer_6_point_C" "layer_9_point_C")
SHIFTS=("wikipedia" "code")

for L in "${LAYERS[@]}"; do
  A0=$CK/sae_gpt_${L}_distA_seed0_060000.pt
  for S in "${SHIFTS[@]}"; do
    python3 $SRC/causal_validation.py \
      --layer "$L" --shift "$S" \
      --sae_A  "$A0" \
      --scores scores_gpt_${L}_${S}.pt \
      --n_each 100 --n_batches 60 \
      2>&1 | tee logs/causal_${L}_${S}.log
  done
done

echo "[05] Causal validation complete."
