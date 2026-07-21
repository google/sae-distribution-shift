# Computational or Data-Specific? Distinguishing Sparse Autoencoder Features via Distribution Shift

Code for the paper *"Computational or Data-Specific? Distinguishing Sparse
Autoencoder Features via Distribution Shift."*

We use **distribution shift** as an instrument to ask whether a sparse
autoencoder (SAE) feature reflects a model's *computation* or merely a
statistical regularity of the *data* the SAE was trained on. A feature is
**computational** if its decoder direction is recoverable across a change of
input distribution (calibrated against a same-distribution, different-seed
ceiling) **and** its causal effect on the model's output is consistent across
that change.

## Repository layout

```
.
├── src/               # all modules (flat)
│   ├── prepare_corpus.py     # unified GPT-2 tokenizer (3 corpora)
│   ├── datasets_gpt.py       # memory-mapped shard loaders
│   ├── gpt_train.py          # base GPT-2 (124M) pretraining; GPT/GPTConfig
│   ├── model_gpt.py          # base-model loading (load_gpt, resolve_module)
│   ├── hellaswag.py          # eval script for GPT-2
│   ├── top_k_sae.py          # Top-K SAE + train step
│   ├── core_infra.py         # activation hooks + async buffer
│   ├── train_sae_gpt.py      # trains one SAE per (layer, dist, seed)
│   ├── matching.py           # cross-distribution matching + index
│   ├── shift_severity.py     # shift severity (mean-shift = linear MMD^2, + covariance term)
│   ├── causal_validation.py  # single-feature ablation + output-KL
│   ├── analyze_gpt.py        # figures (PDF/PNG) + summary.csv
│   ├── bootstrap_causal_ci.py# per-band bootstrap CIs
│   └── pooled_causal.py      # primary pooled partial correlation
├── scripts/           # ordered pipeline (01_… to 06_…)
├── configs/           # experiment.yaml (documented settings)
├── results/           # summary.csv + figures (committed)
└── docs/              # REPRODUCE.md
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"   # scripts use bare imports
```

A CUDA GPU (experiments: one NVIDIA A100 80 GB) is needed for training;
analysis runs on CPU.

## Data

All corpora are public and download automatically from the Hugging Face Hub;
nothing is committed.

| Role | Corpus | Hugging Face id |
|------|--------|-----------------|
| Reference (A) | FineWeb-Edu | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) |
| Mild shift (B) | Wikipedia | `wikimedia/wikipedia` (`20231101.en`) |
| Strong shift (B) | CodeParrot | `codeparrot/codeparrot-clean` |

## Reproduce

See `docs/REPRODUCE.md` for the full walkthrough. In short:

```bash
bash scripts/01_prepare_data.sh       # tokenize corpora -> .npy shards
bash scripts/02_train_base_model.sh   # pretrain base GPT (-> model_19072.pt)
bash scripts/03_train_saes.sh         # train Top-K SAEs
bash scripts/04_run_matching.sh       # severity + computationality index
bash scripts/05_causal_validation.sh  # ablation + output-KL
bash scripts/06_analysis.sh           # figures, summary.csv, statistics
```

Headline outputs: survival fractions (0.656 → 0.150), nesting fractions
(0.882 / 0.865 / 0.866), and the pooled partial correlation
r = +0.285, 95% CI [+0.225, +0.341].

## Notes

- `model_gpt.load_gpt()` loads `model_19072.pt` from the working directory —
  place the final base checkpoint there (or edit the path).
- SAE parameter-init seeds are fixed and reported; data sampling uses an
  independent stream. The bootstrap uses a fixed seed, so CIs reproduce exactly.
- Figures embed TrueType fonts (`pdf.fonttype = 42`).

## License

sae-distribution-shift is released under the Apache 2.0 license.

```
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
## Disclaimer

This is not an officially supported Google product.

