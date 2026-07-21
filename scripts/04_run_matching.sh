#!/usr/bin/env bash
# 04_run_matching.sh — shift severity (MMD^2) + cross-distribution matching.
# Chain: shift_severity.py -> severity_<L>_<S>.pt ; matching.py -> scores_gpt_<L>_<S>.pt
set -euo pipefail
SRC=src
CK=checkpoints

LAYERS=("layer_3_point_C" "layer_6_point_C" "layer_9_point_C")
SHIFTS=("wikipedia" "code")

# NOTE: adjust the _060000 step suffix to the actual final-step checkpoint names.
for L in "${LAYERS[@]}"; do
  A0=$CK/sae_gpt_${L}_distA_seed0_060000.pt   # reference dictionary
  A1=$CK/sae_gpt_${L}_distA_seed1_060000.pt   # ceiling (seed control)
  for S in "${SHIFTS[@]}"; do
    B=$CK/sae_gpt_${L}_dist_${S}_seed0_060000.pt

    python3 $SRC/shift_severity.py \
      --layer "$L" --shift "$S" --sae "$A0" \
      --out severity_${L}_${S}.pt

    python3 $SRC/matching.py \
      --layer "$L" \
      --sae_A "$A0" --sae_B "$B" --sae_Aseed "$A1" \
      --severity severity_${L}_${S}.pt \
      --out scores_gpt_${L}_${S}.pt
  done
done

echo "[04] Severity + matching complete."
