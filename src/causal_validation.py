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
Causal validation: does the representational computationality index predict a CONSISTENT
causal role across the shift, BEYOND what activation frequency alone explains?

For feature i, on a batch from a given distribution:
  1. capture clean activation x at the target layer
  2. inject SAE reconstruction x_hat (full)          -> output distribution P_full
  3. inject reconstruction with feature i zeroed      -> output distribution P_abl
  4. effect_i = mean KL( P_full || P_abl )
Injecting reconstructions in both cases cancels reconstruction error, isolating feature i.

We measure effect on dist A (prose) and dist B (the shift). A computational feature should
have effect_A ~ effect_B (consistent causal role); a data-specific feature should not.

CONFOUND CONTROL: frequent features can look both stable and causally important for trivial
reasons. We sample the tested features in matched frequency bands (so high- and low-index
groups have comparable frequency distributions) and also record each feature's frequency so
the analysis can partial it out. This is what makes the index->computational claim defensible.
"""
import argparse
import torch
import torch.nn.functional as F

from top_k_sae import TopKSAE
from model_gpt import load_gpt, resolve_module
from datasets_gpt import build_loader


def load_sae(path, device):
    ck = torch.load(path, map_location=device)
    m = ck["meta"]
    sae = TopKSAE(m["d_model"], m["expansion"], m["k"]).to(device).eval()
    sae.load_state_dict({k:v for k,v in ck["sae"].items() if k != "W_dec"}, strict=False)
    return sae, m


class Patcher:
    def __init__(self, module):
        self.module, self.replacement, self.handle = module, None, None

    def __enter__(self):
        def hook(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            r = self.replacement.to(t.dtype).view_as(t)
            return (r,) + out[1:] if isinstance(out, tuple) else r
        self.handle = self.module.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.handle.remove()


def select_frequency_matched(comp_index, act_freq, n_each, n_bands=10):
    """
    Pick n_each high-index and n_each low-index features with MATCHED frequency distributions,
    by stratifying on log-frequency bands and drawing equally from the index extremes in each
    band. Removes the "high index just means high frequency" confound from the selection.
    """
    valid = act_freq > 0
    logf = torch.log10(act_freq + 1e-12)
    lo, hi = logf[valid].min(), logf[valid].max()
    edges = torch.linspace(lo, hi, n_bands + 1)
    top, bot = [], []
    per_band = max(1, n_each // n_bands)
    for b in range(n_bands):
        m = valid & (logf >= edges[b]) & (logf <= edges[b + 1])
        idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        ci = comp_index[idx]
        order = torch.argsort(ci, descending=True)
        k = min(per_band, idx.numel() // 2)
        top += idx[order[:k]].tolist()
        bot += idx[order[-k:]].tolist()
    return top[:n_each], bot[:n_each]


@torch.no_grad()
def feature_effects(model, module, sae, cap, x, feat_ids):
    # Base activation capture (capture hook active here).
    cap["enabled"] = True
    _ = model(x)
    act = cap["act"]
    B, S, D = act.shape
    flat = act.reshape(-1, D).float()
    x_hat, z = sae(flat)

    # Precompute the decoder ONCE (was recomputed per feature -> huge waste).
    Wdec = sae._decoder()
    b_dec = sae.b_dec

    # Disable the capture hook for all patched forwards so it doesn't overwrite cap['act']
    # and doesn't add work. The Patcher replace-hook is what we want firing now.
    cap["enabled"] = False

    full = x_hat.reshape(B, S, D)
    with Patcher(module) as pt:
        pt.replacement = full
        out = model(x); logits = out[0] if isinstance(out, tuple) else out
        logp_full = F.log_softmax(logits[:, -1, :].float(), dim=-1)

    eff = torch.empty(len(feat_ids), device=x.device)
    for n, i in enumerate(feat_ids):
        # Ablate ONE feature without cloning the whole [N, d_sae] code: subtract that
        # feature's contribution from the full reconstruction directly.
        # x_abl = x_hat - z[:,i] (outer) Wdec[i]
        contrib = torch.outer(z[:, i], Wdec[i])          # [N, d_model]
        x_abl = (x_hat - contrib).reshape(B, S, D)
        with Patcher(module) as pt:
            pt.replacement = x_abl
            out = model(x); logits = out[0] if isinstance(out, tuple) else out
            logp_abl = F.log_softmax(logits[:, -1, :].float(), dim=-1)
        eff[n] = (logp_full.exp() * (logp_full - logp_abl)).sum(-1).mean()
    return eff


def run(sae_A, scores_path, layer_key, shift, paths, n_each, n_batches):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_gpt(device)
    sae, meta = load_sae(sae_A, device)
    module = resolve_module(model, layer_key)

    cap = {"act": None, "enabled": True}
    def chook(_m, _i, out):
        if not cap.get("enabled", True):
            return  # disabled during patched forwards so it doesn't overwrite cap['act']
        cap["act"] = (out[0] if isinstance(out, tuple) else out).detach()
    h = module.register_forward_hook(chook)

    sd = torch.load(scores_path)
    comp_index, act_freq = sd["comp_index"], sd["act_freq"]
    top, bot = select_frequency_matched(comp_index, act_freq, n_each)
    feat_ids = top + bot

    eff = {}
    print(f"causal: {len(feat_ids)} features ({len(top)} top / {len(bot)} bottom), "
          f"{n_batches} batches/dist", flush=True)
    for dist in ("A", "B"):
        loader = build_loader(dist, shift, paths, device=device)
        acc = torch.zeros(len(feat_ids), device=device)
        for bi in range(n_batches):
            acc += feature_effects(model, module, sae, cap, loader.next_batch(), feat_ids)
            print(f"  dist {dist} batch {bi+1}/{n_batches} done", flush=True)
        eff[dist] = (acc / n_batches).cpu()
    h.remove()

    torch.save({
        "feat_ids": feat_ids,
        "is_top": [True] * len(top) + [False] * len(bot),
        "comp_index": comp_index[feat_ids],
        "act_freq": act_freq[feat_ids],
        "effect_A": eff["A"], "effect_B": eff["B"],
        "shift": shift, "meta": meta,
    }, f"causal_gpt_{layer_key}_{shift}.pt")
    print(f"saved causal_gpt_{layer_key}_{shift}.pt  "
          f"({len(top)} top / {len(bot)} bottom, frequency-matched)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sae_A", required=True)
    p.add_argument("--scores", required=True, help="matching.py output (carries act_freq)")
    p.add_argument("--layer", required=True)
    p.add_argument("--shift", default="code")
    p.add_argument("--n_each", type=int, default=50)
    p.add_argument("--n_batches", type=int, default=40)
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
    run(a.sae_A, a.scores, a.layer, a.shift, paths, a.n_each, a.n_batches)