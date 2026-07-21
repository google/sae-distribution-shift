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
Shift severity: how far apart are the prose (A) and shifted (B) activation distributions at
the target layer, in the model's OWN activation space. Severity is the PRIMARY axis, so this
runs once per (layer, shift) cell; the resulting MMD2 value is saved and later attached to
that cell as the severity covariate for the per-band and pooled causal analyses.

  MMD2    : a combined first- and second-moment severity index on features standardized by
            A's stats. It sums (i) the squared mean shift ||mean_A - mean_B||^2, which equals
            the linear-kernel MMD^2, and (ii) a Frobenius-norm covariance-difference term that
            captures second-moment changes the mean term alone misses. 0 = identical, larger =
            more severe. Bandwidth-free, scale-controlled. NOTE: this is not textbook linear
            MMD^2 (which is the mean term only); the covariance term is a deliberate extension.
  FVU gap : optional cross-check — how much worse the dist-A SAE reconstructs dist B than A.
"""
import argparse
import torch

from model_gpt import load_gpt
from datasets_gpt import build_loader
from core_infra import ActivationHookManager
from top_k_sae import TopKSAE


@torch.no_grad()
def collect(model, layer_key, loader, n_vectors, device):
    mgr = ActivationHookManager()
    mgr.register_model_hooks(model, model_type="language")
    chunks, got = [], 0
    while got < n_vectors:
        x = loader.next_batch()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _ = model(x)
        if layer_key in mgr.activations:
            a = mgr.activations[layer_key].float()
            chunks.append(a.cpu()); got += a.shape[0]
        mgr.activations.clear()
    mgr.clear_hooks()
    return torch.cat(chunks, 0)[:n_vectors]


def linear_mmd2(A, B):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A = (A - mu) / sd
    B = (B - mu) / sd
    mean_term = (A.mean(0) - B.mean(0)).pow(2).sum()
    cov_term = (A.T @ A / A.shape[0] - B.T @ B / B.shape[0]).pow(2).sum().sqrt()
    return float(mean_term + cov_term)


@torch.no_grad()
def reconstruct_fvu(sae, X, device):
    X = X.to(device).float()
    x_hat, _ = sae(X)
    resid = x_hat - X
    return float(resid.pow(2).sum() / ((X - X.mean(0)).pow(2).sum() + 1e-8))


def run(layer_key, shift, paths, n_vectors, sae_path, out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_gpt(device)
    A = collect(model, layer_key, build_loader("A", shift, paths, device), n_vectors, device)
    B = collect(model, layer_key, build_loader("B", shift, paths, device), n_vectors, device)

    mmd2 = linear_mmd2(A, B)
    result = {"model_type": "gpt", "layer_key": layer_key, "shift": shift, "mmd2": mmd2}

    if sae_path:
        ck = torch.load(sae_path, map_location=device)
        m = ck["meta"]
        sae = TopKSAE(m["d_model"], m["expansion"], m["k"]).to(device).eval()
        sae.load_state_dict({k:v for k,v in ck["sae"].items() if k != "W_dec"}, strict=False)
        fvu_A, fvu_B = reconstruct_fvu(sae, A, device), reconstruct_fvu(sae, B, device)
        result.update({"fvu_A": fvu_A, "fvu_B": fvu_B, "fvu_gap": fvu_B - fvu_A})
        print(f"[gpt {layer_key} shift={shift}] MMD2 {mmd2:.4f} | "
              f"FVU_A {fvu_A:.3f} FVU_B {fvu_B:.3f} gap {fvu_B - fvu_A:+.3f}")
    else:
        print(f"[gpt {layer_key} shift={shift}] MMD2 {mmd2:.4f}")

    torch.save(result, out_path)
    print(f"  saved {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layer", required=True)
    p.add_argument("--shift", default="code")
    p.add_argument("--n_vectors", type=int, default=200_000)
    p.add_argument("--sae", default=None, help="dist-A SAE for the FVU-gap cross-check")
    p.add_argument("--out", required=True)
    p.add_argument("--prose_dir", default="edu_fineweb10B")
    p.add_argument("--prose_pattern", default="edufineweb_train_*.npy")
    p.add_argument("--wikipedia_dir", default="wikipedia_tokens")
    p.add_argument("--wikipedia_pattern", default="wikipedia_train_*.npy")
    p.add_argument("--code_dir", default="code_tokens")
    p.add_argument("--code_pattern", default="code_train_*.npy")
    a = p.parse_args()
    paths = {"prose_dir": a.prose_dir, "prose_pattern": a.prose_pattern,
             "wikipedia_dir": a.wikipedia_dir, "wikipedia_pattern": a.wikipedia_pattern,
             "code_dir": a.code_dir, "code_pattern": a.code_pattern}
    run(a.layer, a.shift, paths, a.n_vectors, a.sae, a.out)