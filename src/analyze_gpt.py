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
Analysis + figures for the GPT-only two-shift computationality study.

Inputs: scores_gpt_<layer>_<shift>.pt (from matching.py)
        causal_gpt_<layer>_<shift>.pt (from causal_validation.py)

Figures (each saved as both .png for preview and .pdf for LaTeX):
  fig1_score_hist         computationality-index distribution per shift (wikipedia vs code)
  fig2_severity           fraction computational vs measured shift severity
  fig3_nesting            survivor nesting — do code-survivors subset wikipedia-survivors?
  fig4_causal             effect_A vs effect_B, coloured by index (causal validation)
  fig5_freq_control        small-multiples: index vs causal consistency within frequency bands
  summary.csv             headline numbers

Mapping to the paper's figure numbers (the internal fig1..fig5 names are just the
code's own labels and do NOT match the paper's numbering):
  fig2_severity      -> Figure 1 (main body)
  fig5_freq_control  -> Figure 2 (main body)
  fig1_score_hist, fig3_nesting, fig4_causal are secondary/appendix figures and do
  not appear in the main paper.
"""
import glob
import csv
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Consistent, colourblind-safe-ish two-shift palette.
SHIFT_COL = {"wikipedia": "#2E8B8B", "code": "#C45B4F"}
SHIFT_LABEL = {"wikipedia": "Wikipedia", "code": "CodeParrot"}

# Global, modest font sizes so text stays legible at column width.
# pdf.fonttype / ps.fonttype = 42 forces TrueType-embedded fonts in vector output.
# The matplotlib default (Type 3) is rejected by AAAI's font check, so we set 42
# here (globally, before any figure is drawn) to keep every exported PDF compliant.
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 160,
})


def save(fig, stem):
    """Save a figure as both PDF (for LaTeX) and PNG (for preview)."""
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def load(prefix):
    out = {}
    for f in sorted(glob.glob(prefix)):
        d = torch.load(f)
        # Resolve shift robustly: causal files carry top-level 'shift'; scores files carry it
        # under severity; fall back to meta. Without this, code and wikipedia scores files
        # both resolve to meta['shift'] (a default) and collide, dropping one from summary.csv.
        shift = (d.get("shift")
                 or (d.get("severity") or {}).get("shift")
                 or d["meta"].get("shift"))
        out[(d["meta"]["layer_key"], shift)] = d
    return out


def layer_depth(key):
    return int(key.split("_")[1])


def layer_label(key):
    return f"layer {layer_depth(key)}"


def causal_consistency(a, b):
    la, lb = np.log10(a + 1e-8), np.log10(b + 1e-8)
    return 1.0 - np.abs(la - lb) / (np.abs(la) + np.abs(lb) + 1e-8)


def fig_score_hist(scores):
    """Index distribution per (layer, shift). Step histograms, distinct colour per
    curve (green=Wikipedia, orange=Code; darker = deeper layer). Legend is arranged
    with all Wikipedia entries in the left column and all Code entries in the right."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    curve_col = {
        (3, "wikipedia"): "#9bd6b4", (6, "wikipedia"): "#3fa66a", (9, "wikipedia"): "#0b6b3a",
        (3, "code"):      "#f7b787", (6, "code"):      "#e2711d", (9, "code"):      "#8c3b00",
    }

    handle_by_key = {}
    for (lk, sh), d in sorted(scores.items()):
        L = layer_depth(lk)
        h = ax.hist(d["comp_index"].numpy(), bins=60, range=(-0.2, 1.2), density=True,
                    histtype="step", linewidth=1.8,
                    color=curve_col.get((L, sh), "gray"))
        # h[2] is the list of patches; take the first as the legend handle
        handle_by_key[(L, sh)] = h[2][0]

    ax.axvline(0, ls=":", c="gray", lw=0.8)
    ax.axvline(1, ls=":", c="gray", lw=0.8)
    ax.set_xlabel("computationality index")
    ax.set_ylabel("density")

    layers = [3, 6, 9]
    ordered_handles, ordered_labels = [], []
    for sh in ("wikipedia", "code"):       
        for L in layers:
            if (L, sh) in handle_by_key:
                ordered_handles.append(handle_by_key[(L, sh)])
                ordered_labels.append(f"{SHIFT_LABEL[sh]} (L{L})")
    ax.legend(ordered_handles, ordered_labels, ncol=2, framealpha=0.9, fontsize=8)
    save(fig, "fig1_score_hist")

def fig_severity(scores):
    """Fraction computational vs MMD2 severity. Scatter only (no connecting line):
    the points alone show the downward relationship, and a connecting line would
    imply a single functional trend across two distinct shift families."""
    fig, ax = plt.subplots(figsize=(6, 4))
    seen_labels = set()
    for (lk, sh), d in sorted(scores.items()):
        sev = (d.get("severity") or {}).get("mmd2")
        if sev is None:
            continue
        label = SHIFT_LABEL.get(sh, sh)
        ax.scatter(sev, d["frac_computational"],
                   color=SHIFT_COL.get(sh, "gray"), s=55,
                   edgecolors="white", linewidths=0.6,
                   label=label if label not in seen_labels else None)
        seen_labels.add(label)
        # annotate each point with its layer, so the depth ordering is visible
        ax.annotate(f"L{layer_depth(lk)}", (sev, d["frac_computational"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7,
                    color="0.3")
    ax.set_xlabel("shift severity (activation-space MMD$^2$)")
    ax.set_ylabel("fraction computational")
    ax.set_ylim(0, max(0.7, ax.get_ylim()[1]))
    ax.legend(title="shift")
    save(fig, "fig2_severity")


def fig_nesting(scores, thresh=0.5):
    """
    Survivor nesting: for a given layer, are the features that survive the STRONG (code) shift
    a subset of those that survive the MILD (wikipedia) shift? Report |code n wiki| / |code|.
    A value near 1 means the strong-shift survivors are nested in the mild-shift survivors —
    the signature of a real computational core.
    """
    layers = sorted({lk for (lk, _) in scores})
    frac_nested = []
    for lk in layers:
        if (lk, "code") in scores and (lk, "wikipedia") in scores:
            code_surv = scores[(lk, "code")]["comp_index"] > thresh
            wiki_surv = scores[(lk, "wikipedia")]["comp_index"] > thresh
            inter = (code_surv & wiki_surv).sum().item()
            denom = code_surv.sum().item()
            frac_nested.append((layer_depth(lk), inter / max(denom, 1)))

    fig, ax = plt.subplots(figsize=(6, 4))
    if frac_nested:
        xs, ys = zip(*sorted(frac_nested))
        ax.plot(xs, ys, "o-", color="#5B4FC4", markersize=8, linewidth=1.5)
        # Zoom the y-axis to the data range so the (small) depth variation is visible,
        # while keeping 1.0 (perfect nesting) in view as the reference.
        lo = min(ys) - 0.05
        ax.set_ylim(lo, 1.02)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="0.3")
        ax.set_xticks(list(xs))
    ax.axhline(1.0, ls=":", c="gray", lw=0.8)
    ax.set_xlabel("layer index")
    ax.set_ylabel("nested fraction  (|code $\\cap$ wiki| / |code|)")
    save(fig, "fig3_nesting")
    return frac_nested


def fig_causal(causal):
    """effect on prose vs effect on shift, coloured by index. High-index features should
    lie near the equal-effect diagonal (consistent causal role across the shift)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = None
    for (lk, sh), d in sorted(causal.items()):
        sc = ax.scatter(d["effect_A"].numpy() + 1e-8, d["effect_B"].numpy() + 1e-8,
                        c=d["comp_index"].numpy(), cmap="viridis", vmin=0, vmax=1,
                        s=18, alpha=0.8, edgecolors="none")
    lims = [1e-6, 1e0]
    ax.plot(lims, lims, "k--", lw=0.8, label="equal effect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("causal effect on prose (KL)")
    ax.set_ylabel("causal effect on shift (KL)")
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="computationality index")
    ax.legend(loc="upper left")
    save(fig, "fig4_causal")


def fig_freq_control(causal):
    """
    Small-multiples confound check. Bin features by activation frequency; within each
    (layer, shift, band) cell, scatter index vs causal consistency and fit a regression
    line. Positive within-cell slopes show the index predicts causal role for reasons
    beyond mere frequency. The grid (rows = layer x shift, cols = band) makes the
    "17 of 18 positive" story visible at a glance.

    Returns the per-band correlation rows for summary.csv (identical computation to before).
    """
    # Gather per-cell data and correlations first (so the CSV numbers are unchanged).
    cells = {}  # (lk, sh, band) -> (ci_array, cons_array, r, n)
    rows = []
    layer_keys = sorted({lk for (lk, _) in causal}, key=layer_depth)
    shifts_present = ["code", "wikipedia"]

    for (lk, sh), d in causal.items():
        ci = d["comp_index"].numpy()
        cons = causal_consistency(d["effect_A"].numpy(), d["effect_B"].numpy())
        logf = np.log10(d["act_freq"].numpy() + 1e-12)
        bands = np.quantile(logf, [0.33, 0.66])
        band_id = np.digitize(logf, bands)
        for b in (0, 1, 2):
            m = band_id == b
            if m.sum() > 3:
                r = float(np.corrcoef(ci[m], cons[m])[0, 1])
                rows.append((lk, sh, b, r, int(m.sum())))
                cells[(lk, sh, b)] = (ci[m], cons[m], r, int(m.sum()))

    # Build the grid: rows = (layer, shift) pairs, cols = bands 0/1/2.
    row_keys = [(lk, sh) for lk in layer_keys for sh in shifts_present]
    nrows, ncols = len(row_keys), 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8, 1.55 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for r_i, (lk, sh) in enumerate(row_keys):
        for c_i, b in enumerate((0, 1, 2)):
            ax = axes[r_i][c_i]
            cell = cells.get((lk, sh, b))
            color = SHIFT_COL.get(sh, "gray")
            if cell is not None:
                x, y, r, n = cell
                ax.scatter(x, y, s=10, alpha=0.5, color=color, edgecolors="none")
                if len(x) > 2 and np.ptp(x) > 0:
                    sl, ic = np.polyfit(x, y, 1)
                    xs = np.linspace(x.min(), x.max(), 50)
                    ax.plot(xs, sl * xs + ic, color="black", lw=1.1)
                    ax.text(0.05, 0.06, f"r={r:+.2f}", transform=ax.transAxes,
                            fontsize=7, color="black")
            ax.tick_params(labelsize=7)
            if r_i == 0:
                ax.set_title(f"freq band {b}", fontsize=9)
            if c_i == 0:
                ax.set_ylabel(f"L{layer_depth(lk)} · {SHIFT_LABEL.get(sh, sh)[:4]}",
                              fontsize=8)

    fig.supxlabel("computationality index", fontsize=10)
    fig.supylabel("causal consistency (prose vs shift)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig5_freq_control")
    return rows


def main():
    scores = load("scores_gpt_*.pt")
    causal = load("causal_gpt_*.pt")
    if scores:
        fig_score_hist(scores)
        fig_severity(scores)
    nesting = fig_nesting(scores) if scores else []
    if causal:
        fig_causal(causal)
    freq_rows = fig_freq_control(causal) if causal else []

    with open("summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "shift", "frac_computational", "mmd2", "fvu_gap",
                    "null_med", "ceil_med", "cross_med"])
        for (lk, sh), d in sorted(scores.items()):
            sev = d.get("severity") or {}
            w.writerow([lk, sh, f"{d['frac_computational']:.3f}",
                        f"{sev.get('mmd2', '')}", f"{sev.get('fvu_gap', '')}",
                        f"{d['null_med']:.3f}", f"{d['ceil_med']:.3f}",
                        f"{float(d['score'].median()):.3f}"])
        w.writerow([])
        w.writerow(["layer", "nesting_fraction(code subset wiki)"])
        for depth, fr in nesting:
            w.writerow([depth, f"{fr:.3f}"])
        w.writerow([])
        w.writerow(["layer", "shift", "freq_band",
                    "corr(index, causal_consistency)", "n"])
        for lk, sh, b, r, n in freq_rows:
            w.writerow([lk, sh, b, f"{r:.3f}", n])
    print("Wrote figures (.pdf + .png) + summary.csv")


if __name__ == "__main__":
    main()