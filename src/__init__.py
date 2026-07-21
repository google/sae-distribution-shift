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
Source package for the SAE distribution-shift computationality study.

Layout is flat: all modules live directly in ``src/``. The scripts use bare
imports (e.g. ``from model_gpt import load_gpt``), so they expect to be run with
``src/`` as the working directory or on ``PYTHONPATH``. From the repository root:

    export PYTHONPATH="$PWD/src:$PYTHONPATH"

or simply ``cd src`` before invoking a script.

Modules
-------
Data
    prepare_corpus.py   unified GPT-2 tokenizer for all three corpora
    datasets_gpt.py     memory-mapped shard loaders

Model
    gpt_train.py        base GPT-2 (124M) pretraining + GPT / GPTConfig classes
    model_gpt.py        base-model loading helper (load_gpt)
    hellaswag.py        zero-shot HellaSwag evaluation

SAE
    top_k_sae.py        Top-K sparse autoencoder + train step
    core_infra.py       activation hooks + asynchronous activation buffer
    train_sae_gpt.py    trains one Top-K SAE per (layer, distribution, seed)

Analysis
    matching.py         cross-distribution cosine matching + computationality index
    shift_severity.py   shift-severity index: mean-shift (= linear MMD^2) + covariance term
    causal_validation.py single-feature ablation + output-KL causal effects
    analyze_gpt.py      figures (PDF/PNG) + summary.csv
    bootstrap_causal_ci.py  per-band bootstrap confidence intervals
    pooled_causal.py    primary pooled partial correlation (controls: freq, layer)
"""
