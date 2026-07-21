# Reproducing the Results

Full pipeline from raw corpora to the paper's statistics and figures. All code
is flat in `src/`; scripts use bare imports, so run with `src/` on your path.

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

## 0. Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

A CUDA GPU is required for training (one A100 80 GB used). Analysis runs on CPU.

## 1. Prepare corpora

```bash
python3 src/prepare_corpus.py --corpus fineweb
python3 src/prepare_corpus.py --corpus wikipedia --streaming --max_shards 20
python3 src/prepare_corpus.py --corpus code --streaming --max_shards 20
```

Outputs (git-ignored): `edu_fineweb10B/`, `wikipedia_tokens/`, `code_tokens/`.

## 2. Pretrain the base model

```bash
python3 src/gpt_train.py
```

One epoch (~19,073 steps at 524,288 tokens/step); expected ~3.07 val loss,
~30.3% HellaSwag. Then make the final checkpoint loadable by name:

```bash
cp <your_final_step_checkpoint>.pt model_19072.pt   # model_gpt.load_gpt() loads this
```

## 3. Train the SAEs

Reference dist A: seed 0 (dictionary) + seed 1 (ceiling). Each shift: one seed.

```bash
for L in layer_3_point_C layer_6_point_C layer_9_point_C; do
  python3 src/train_sae_gpt.py --dist A --layer "$L" --seed 0
  python3 src/train_sae_gpt.py --dist A --layer "$L" --seed 1
  python3 src/train_sae_gpt.py --dist B --shift wikipedia --layer "$L" --seed 0
  python3 src/train_sae_gpt.py --dist B --shift code      --layer "$L" --seed 0
done
```

Writes `checkpoints/sae_gpt_<layer>_<disttag>_seed<n>_<step>.pt`
(`disttag` = `distA` for the reference, `dist_<shift>` for a shift).
Each SAE: Top-K, expansion 8 (d_sae=6144), k=32, 60k steps, batch 8192,
Adam lr 3e-4. Init seed and data-sampling seed are decoupled.

## 4. Severity + matching

- **Severity values have minor run-to-run variance.** `shift_severity.py` samples
  activations using a time-derived seed (the same decorrelation mechanism used in
  SAE training), so recomputed MMD² values differ slightly between runs (e.g.,
  ±1–2%). The *ordering* is robust — the CodeParrot shift is consistently an order
  of magnitude more severe than the Wikipedia shift at every layer — which is the
  property the analysis relies on. The exact MMD² decimals in Table 1 are from a
  single run; reruns reproduce the ordering and ranges, not the exact values.

```bash
CK=checkpoints
for L in layer_3_point_C layer_6_point_C layer_9_point_C; do
  A0=$CK/sae_gpt_${L}_distA_seed0_060000.pt   # reference dictionary
  A1=$CK/sae_gpt_${L}_distA_seed1_060000.pt   # ceiling (seed control)
  for S in wikipedia code; do
    B=$CK/sae_gpt_${L}_dist_${S}_seed0_060000.pt
    python3 src/shift_severity.py --layer "$L" --shift "$S" --sae "$A0" \
      --out severity_${L}_${S}.pt
    python3 src/matching.py --layer "$L" \
      --sae_A "$A0" --sae_B "$B" --sae_Aseed "$A1" \
      --severity severity_${L}_${S}.pt \
      --out scores_gpt_${L}_${S}.pt
  done
done
```

Adjust the `_060000` step suffix to your actual final-checkpoint names.
Produces `scores_gpt_<layer>_<shift>.pt`.

## 5. Causal validation

```bash
CK=checkpoints; mkdir -p logs
for L in layer_3_point_C layer_6_point_C layer_9_point_C; do
  A0=$CK/sae_gpt_${L}_distA_seed0_060000.pt
  for S in wikipedia code; do
    python3 src/causal_validation.py --layer "$L" --shift "$S" \
      --sae_A "$A0" --scores scores_gpt_${L}_${S}.pt \
      --n_each 100 --n_batches 60 \
      2>&1 | tee logs/causal_${L}_${S}.log
  done
done
```

Produces `causal_gpt_<layer>_<shift>.pt`.

## 6. Figures + statistics

```bash
python3 src/analyze_gpt.py
python3 src/bootstrap_causal_ci.py --glob "causal_gpt_*.pt" --B 10000
python3 src/pooled_causal.py --glob "causal_gpt_*.pt"
```

Expected headline numbers:

| Quantity | Value |
|----------|-------|
| Survival (frac. computational) | 0.656 → 0.150 (Wiki L3 → Code L9) |
| Nesting fraction (code ⊆ wiki) | 0.882, 0.865, 0.866 (L3, L6, L9) |
| Pooled partial r | +0.285, 95% CI [+0.225, +0.341] |

## Notes

- Data shards and checkpoints are git-ignored (large); the code regenerates
  them and corpora download from the Hugging Face Hub.
- Bootstrap uses fixed seeds, so confidence intervals reproduce exactly.
- Figures embed TrueType fonts (`pdf.fonttype = 42`).
