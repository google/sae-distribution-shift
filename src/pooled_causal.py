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

"""
Pooled causal analysis — the properly-powered primary statistic for the causal claim.

Per-band-per-layer-per-shift slicing gives ~30 features/cell, which is underpowered: most
individual correlations have CIs straddling zero even though the aggregate pattern is clearly
positive. The correct test of "the index predicts causal consistency, controlling for
activation frequency" is a POOLED regression across all features, with log-frequency and
layer as covariates. This keeps the frequency confound control while recovering the
statistical power lost to slicing.

Reports, per shift (and pooled across shifts):
  - partial correlation of index with causal consistency, controlling for log-frequency (+layer)
  - OLS coefficient on the index, its 95% CI and p-value
  - a bootstrap CI on the partial correlation as a distribution-free cross-check

No new compute; reads the existing causal_gpt_*.pt files.
Usage: python3 pooled_causal.py --glob "causal_gpt_*.pt"
"""
import argparse
import glob
import numpy as np
import torch
from math import erfc, sqrt



def causal_consistency(a, b):
    la, lb = np.log10(a + 1e-8), np.log10(b + 1e-8)
    return 1.0 - np.abs(la - lb) / (np.abs(la) + np.abs(lb) + 1e-8)


def zscore(x):
    s = x.std()
    return (x - x.mean()) / (s + 1e-12)


def ols(y, X):
    """Return beta, standard errors, t-stats. X already includes an intercept column."""
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    dof = max(n - k, 1)
    sigma2 = (resid @ resid) / dof
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    t = beta / (se + 1e-12)
    return beta, se, t, dof


def t_to_p(t, dof):
    # two-sided p-value via a normal approximation (dof is large here, so this is accurate)
    z = abs(t)
    return erfc(z / sqrt(2))


def partial_corr_index(cons, idx, logf, layer_codes):
    """Partial correlation of idx with cons, controlling for logf and layer dummies.
    Computed as correlation of residuals after regressing each on the controls."""
    n = len(cons)
    # build control matrix: intercept + logf + layer dummies (drop first level)
    levels = sorted(set(layer_codes))
    dummies = np.zeros((n, len(levels) - 1))
    for j, lv in enumerate(levels[1:]):
        dummies[:, j] = (layer_codes == lv).astype(float)
    C = np.column_stack([np.ones(n), zscore(logf), dummies])
    # residualize cons and idx on C
    def resid(v):
        b = np.linalg.pinv(C.T @ C) @ C.T @ v
        return v - C @ b
    rc, ri = resid(cons), resid(idx)
    if rc.std() < 1e-12 or ri.std() < 1e-12:
        return np.nan
    return np.corrcoef(rc, ri)[0, 1]


def load_all(files):
    rows = []
    for f in files:
        d = torch.load(f, map_location="cpu")
        lk = d["meta"]["layer_key"]
        shift = d.get("shift") or (d.get("severity") or {}).get("shift") or d["meta"].get("shift")
        idx = d["comp_index"].numpy()
        cons = causal_consistency(d["effect_A"].numpy(), d["effect_B"].numpy())
        logf = np.log10(d["act_freq"].numpy() + 1e-12)
        layer_num = int(lk.split("_")[1])
        for i in range(len(idx)):
            rows.append((lk, shift, layer_num, idx[i], cons[i], logf[i]))
    return rows


def analyze(rows, label):
    if len(rows) < 10:
        print(f"  [{label}] too few rows ({len(rows)})")
        return
    idx = np.array([r[3] for r in rows])
    cons = np.array([r[4] for r in rows])
    logf = np.array([r[5] for r in rows])
    layers = np.array([r[2] for r in rows])

    # OLS: cons ~ intercept + index + logf (+ layer dummies)
    n = len(rows)
    levels = sorted(set(layers))
    dummies = np.zeros((n, max(len(levels) - 1, 0)))
    for j, lv in enumerate(levels[1:]):
        dummies[:, j] = (layers == lv).astype(float)
    X = np.column_stack([np.ones(n), zscore(idx), zscore(logf)] +
                        ([dummies] if dummies.shape[1] else []))
    beta, se, t, dof = ols(cons, X)
    p_idx = t_to_p(t[1], dof)
    ci_lo, ci_hi = beta[1] - 1.96 * se[1], beta[1] + 1.96 * se[1]

    # partial correlation (distribution-free cross-check via bootstrap)
    pc = partial_corr_index(cons, idx, logf, layers)
    rng = np.random.default_rng(0)
    bs = np.empty(5000)
    for i in range(5000):
        s = rng.integers(0, n, n)
        bs[i] = partial_corr_index(cons[s], idx[s], logf[s], layers[s])
    bs = bs[~np.isnan(bs)]
    plo, phi = np.percentile(bs, [2.5, 97.5])

    print(f"  [{label}]  n={n}")
    print(f"    partial r(index, consistency | freq, layer) = {pc:+.3f}  "
          f"95% CI [{plo:+.3f}, {phi:+.3f}]  P(r>0)={np.mean(bs>0):.3f}")
    print(f"    OLS beta_index (standardized)              = {beta[1]:+.4f}  "
          f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]  p={p_idx:.2e}")
    verdict = "SIGNIFICANT positive" if (plo > 0 and p_idx < 0.05) else \
              ("significant negative" if phi < 0 else "not significant")
    print(f"    verdict: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="causal_gpt_*.pt")
    a = ap.parse_args()
    files = sorted(glob.glob(a.glob))
    if not files:
        print(f"no files matched {a.glob}"); return
    rows = load_all(files)
    print(f"loaded {len(rows)} feature-observations from {len(files)} files\n")

    print("=== POOLED (all shifts, all layers; controls: log-freq + layer) ===")
    analyze(rows, "all")
    print("\n=== BY SHIFT (controls: log-freq + layer) ===")
    for sh in sorted(set(r[1] for r in rows)):
        analyze([r for r in rows if r[1] == sh], sh)
    print("\n=== BY LAYER (controls: log-freq; both shifts pooled) ===")
    for lk in sorted(set(r[0] for r in rows)):
        analyze([r for r in rows if r[0] == lk], lk)

    print("\nReading: the POOLED partial correlation is the primary statistic — it tests "
          "whether the index predicts causal consistency after removing frequency (the "
          "confound) and layer. Per-band CIs (bootstrap_causal_ci.py) are the supporting, "
          "lower-powered view.")


if __name__ == "__main__":
    main()