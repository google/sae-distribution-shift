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
Bootstrap 95% confidence intervals for the per-frequency-band correlation between the
computationality index and causal consistency.

Replicates analyze_gpt.py's fig5 computation exactly (same causal_consistency, same band
quantiles), then resamples features WITH REPLACEMENT within each band to estimate the
sampling distribution of the correlation. This tells you which "negative" bands genuinely
exclude zero vs. which are just noise straddling zero at small n.

This changes NO analysis choices — it only quantifies uncertainty on the numbers you already
reported. Usage:
    python3 bootstrap_causal_ci.py --glob "causal_gpt_*.pt" --B 10000
"""
import argparse
import glob
import numpy as np
import torch


def causal_consistency(a, b):
    # identical to analyze_gpt.py
    la, lb = np.log10(a + 1e-8), np.log10(b + 1e-8)
    return 1.0 - np.abs(la - lb) / (np.abs(la) + np.abs(lb) + 1e-8)


def pearson(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def boot_ci(ci_vals, cons_vals, n_boot, rng):
    """Bootstrap distribution of the correlation within one band."""
    n = len(ci_vals)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan
    obs = pearson(ci_vals, cons_vals)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)            # resample features with replacement
        stats[i] = pearson(ci_vals[idx], cons_vals[idx])
    stats = stats[~np.isnan(stats)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    # fraction of bootstrap correlations > 0  (one-sided evidence of positive relationship)
    frac_pos = float(np.mean(stats > 0))
    return obs, lo, hi, frac_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="causal_gpt_*.pt")
    ap.add_argument("--B", type=int, default=10000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    files = sorted(glob.glob(a.glob))
    if not files:
        print(f"no files matched {a.glob}")
        return

    print(f"{'layer':<16}{'shift':<11}{'band':<5}{'n':<5}{'corr':>8}"
          f"{'95% CI':>20}{'P(r>0)':>9}{'   verdict'}")
    print("-" * 86)

    for f in files:
        d = torch.load(f, map_location="cpu")
        lk = d["meta"]["layer_key"]
        shift = d.get("shift") or (d.get("severity") or {}).get("shift") or d["meta"].get("shift")
        ci = d["comp_index"].numpy()
        cons = causal_consistency(d["effect_A"].numpy(), d["effect_B"].numpy())
        logf = np.log10(d["act_freq"].numpy() + 1e-12)
        bands = np.quantile(logf, [0.33, 0.66])
        band_id = np.digitize(logf, bands)

        for b in (0, 1, 2):
            m = band_id == b
            obs, lo, hi, fp = boot_ci(ci[m], cons[m], a.B, rng)
            if np.isnan(obs):
                continue
            # verdict: does the 95% CI exclude zero?
            if lo > 0:
                verdict = "positive (excludes 0)"
            elif hi < 0:
                verdict = "NEGATIVE (excludes 0)"
            else:
                verdict = "~zero (CI straddles 0)"

            print(f"{lk:<16}{shift:<11}{b:<5}{int(m.sum()):<5}{obs:>8.3f}"
                    f"   [{lo:>8.5f},{hi:>8.5f}]{fp:>9.4f}   {verdict}")

    print("-" * 86)
    print("Reading: 'positive (excludes 0)' = real positive signal. "
          "'~zero' = noise, not evidence against the thesis. "
          "'NEGATIVE' = genuinely negative, must explain.")
    print("P(r>0) is the bootstrap fraction of resamples with positive correlation "
          "(closer to 1.0 = stronger one-sided evidence).")


if __name__ == "__main__":
    main()