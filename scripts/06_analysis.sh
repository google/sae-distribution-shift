#!/usr/bin/env bash
# 06_analysis.sh — figures + summary.csv, per-band bootstrap CIs, pooled stat.
set -euo pipefail
SRC=src
mkdir -p logs results/figures

# Figures (PDF+PNG, TrueType fonts) and summary.csv.
python3 $SRC/analyze_gpt.py 2>&1 | tee logs/analyze.log

# Per-band bootstrap CIs (18 cells, 10,000 resamples, fixed seed).
python3 $SRC/bootstrap_causal_ci.py --glob "causal_gpt_*.pt" --B 10000 \
  2>&1 | tee logs/bootstrap_ci.log

# Primary pooled partial correlation (controls: log-freq + layer; 5,000 boot).
python3 $SRC/pooled_causal.py --glob "causal_gpt_*.pt" \
  2>&1 | tee logs/pooled_causal.log

# Collect committed outputs.
cp -f summary.csv results/ 2>/dev/null || true
cp -f fig*_*.pdf fig*_*.png results/figures/ 2>/dev/null || true

echo "[06] Analysis complete. See results/ and logs/."
