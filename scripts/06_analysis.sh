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
