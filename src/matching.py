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
Representational computationality index for GPT.

score_A_vs_B[i] = max_j cos( W_dec_A[i], W_dec_B[j] )   (decoder rows are unit-norm)

Calibrated between two anchors:
  NULL (floor)    : A vs a random unit-norm dictionary -> chance match level from
                    overcompleteness (lower anchor)
  CEILING (upper) : A vs A' (same distribution, prose, different seed) -> the best
                    achievable match given seed noise (upper anchor)
  comp_index[i] = (score - null_med) / (ceiling_med - null_med)
                  0 = no better than chance ; 1 = as recoverable as seed noise allows

We ALSO record each reference feature's activation frequency on dist A. This is the key
confound control for the causal validation: frequent features can trivially look both stable
AND causally important, so the causal analysis must show the index predicts causal consistency
*beyond* what frequency alone explains. Frequency travels with the scores so the validation
can partial it out (see pooled_causal.py).
"""
import argparse
import torch

from top_k_sae import TopKSAE
from model_gpt import load_gpt
from core_infra import ActivationHookManager
from datasets_gpt import build_loader


def load_decoder(path, device):
    ckpt = torch.load(path, map_location=device)
    W = ckpt["sae"]["W_dec"]
    W = W / (W.norm(dim=1, keepdim=True) + 1e-8)
    return W.to(device), ckpt["meta"]


def max_cosine(W_a, W_b, chunk=512):
    best = torch.empty(W_a.shape[0], device=W_a.device)
    bidx = torch.empty(W_a.shape[0], dtype=torch.long, device=W_a.device)
    for s in range(0, W_a.shape[0], chunk):
        sim = W_a[s:s + chunk] @ W_b.T
        v, j = sim.max(dim=1)
        best[s:s + chunk] = v
        bidx[s:s + chunk] = j
    return best, bidx


def random_dictionary(d_sae, d_model, device, seed=1234):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = torch.randn(d_sae, d_model, generator=g).to(device)
    return W / (W.norm(dim=1, keepdim=True) + 1e-8)


@torch.no_grad()
def activation_frequency(sae_A_path, layer_key, paths, n_batches, device):
    """Fraction of tokens on dist A for which each reference feature is active (in the top-k)."""
    ck = torch.load(sae_A_path, map_location=device)
    m = ck["meta"]
    sae = TopKSAE(m["d_model"], m["expansion"], m["k"]).to(device).eval()
    sae.load_state_dict({k:v for k,v in ck["sae"].items() if k != "W_dec"}, strict=False)

    model, _ = load_gpt(device)
    mgr = ActivationHookManager()
    mgr.register_model_hooks(model, model_type="language")
    loader = build_loader("A", "code", paths, device=device)  # dist A ignores the shift arg

    freq = torch.zeros(m["d_model"] * m["expansion"], device=device)
    seen = 0
    for _ in range(n_batches):
        x = loader.next_batch()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _ = model(x)
        if layer_key in mgr.activations:
            a = mgr.activations[layer_key].float()
            _, z = sae(a)
            freq += (z != 0).float().sum(0)
            seen += a.shape[0]
        mgr.activations.clear()
    mgr.clear_hooks()
    return (freq / max(seen, 1)).cpu()


def run(sae_A, sae_B, sae_Aseed, layer_key, paths, severity_path, freq_batches, out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W_a, meta = load_decoder(sae_A, device)
    W_b, _ = load_decoder(sae_B, device)
    W_a2, _ = load_decoder(sae_Aseed, device)

    score, match_idx = max_cosine(W_a, W_b)
    ceiling, _ = max_cosine(W_a, W_a2)
    null, _ = max_cosine(W_a, random_dictionary(W_b.shape[0], W_b.shape[1], device))

    null_med, ceil_med = null.median(), ceiling.median()
    comp_index = (score - null_med) / (ceil_med - null_med + 1e-8)

    freq = activation_frequency(sae_A, layer_key, paths, freq_batches, device)

    severity = None
    if severity_path:
        sev = torch.load(severity_path)
        severity = {"mmd2": sev.get("mmd2"), "fvu_gap": sev.get("fvu_gap"),
                    "shift": sev.get("shift")}

    frac_comp = (comp_index > 0.5).float().mean().item()
    # derive the true shift from severity (correct) rather than sae_A's stale meta
    true_shift = (severity or {}).get("shift") or meta.get("shift")
    print(f"[gpt {layer_key} shift={true_shift}] "
        f"null {null_med:.3f} | ceiling {ceil_med:.3f} | cross {score.median():.3f}"
        + (f" | MMD2 {severity['mmd2']:.4f}" if severity else ""))
    print(f"  fraction computational (index>0.5): {frac_comp:.3f}")

    torch.save({
        "score": score.cpu(), "match_idx": match_idx.cpu(),
        "ceiling": ceiling.cpu(), "null": null.cpu(),
        "comp_index": comp_index.cpu(), "act_freq": freq,
        "null_med": float(null_med), "ceil_med": float(ceil_med),
        "frac_computational": frac_comp, "severity": severity, "meta": meta,
    }, out_path)
    print(f"  saved {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sae_A", required=True)
    p.add_argument("--sae_B", required=True)
    p.add_argument("--sae_Aseed", required=True)
    p.add_argument("--layer", required=True)
    p.add_argument("--severity", default=None)
    p.add_argument("--freq_batches", type=int, default=40)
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
    run(a.sae_A, a.sae_B, a.sae_Aseed, a.layer, paths, a.severity, a.freq_batches, a.out)