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
Train one Top-K SAE for the GPT computationality study.

Per (layer, shift) we need three dictionaries:
  - SAE_A     : prose reference,        seed 0
  - SAE_B     : the shift rung,         seed 0
  - SAE_Aseed : prose reference,        seed 1   (ceiling / seed control)

SAE_A and SAE_Aseed are shared across all shifts at a given layer (the reference doesn't
depend on the shift), so we only train them once per layer.

Reuses the FIXED TopKSAE + train_sae_step and the streaming buffer.
"""
import os
import time
import argparse
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

# A100 throughput: enable TF32 tensor cores for the float32 SAE matmuls.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

from top_k_sae import TopKSAE, train_sae_step
from core_infra import ActivationHookManager, AsynchronousActivationBuffer
from model_gpt import load_gpt
from datasets_gpt import build_loader

MIN_BUFFER = 500_000
WARMUP, TOTAL = 1_000, 60_000


def make_sched(opt, warmup, total):
    # Returns a LambdaLR MULTIPLIER on the base LR (3e-4): warmup 0->1, then
    # cosine decay 1->0.1. Actual LR therefore peaks at 3e-4 and floors at 3e-5.
    def fn(s):
        if s < warmup:
            return s / max(1, warmup)
        prog = (s - warmup) / max(1, total - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.tensor(prog * 3.14159)).item())
    return LambdaLR(opt, fn)


def run(dist, shift, layer_key, seed, paths, expansion, k, buffer_size, steps_per_push,
        fwd_batch, buffer_device, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_gpt(device)

    manager = ActivationHookManager()
    manager.register_model_hooks(model, model_type="language")

    # Independent run-specific seed for DATA sampling (shard order + buffer index sampling).
    # Decoupled from the init seed: if data sampling were locked to the init seed, two same-seed
    # runs would replay an identical data trajectory and converge to the same dictionary
    # regardless of input distribution — the bug that made cross-distribution matching read ~0.99.
    sample_seed = (seed * 1_000_003 + int(time.time_ns() % 1_000_000)) % (2**31)

    loader = build_loader(dist, shift, paths, device=device, shuffle_seed=sample_seed)
    # bigger frozen-GPT forward batch fills the buffer faster per (expensive) forward pass
    if hasattr(loader, "B"):
        loader.B = fwd_batch

    buffer = AsynchronousActivationBuffer(max_size=buffer_size, d_model=cfg.n_embd,
                                          device=buffer_device, sample_seed=sample_seed)

    # Seed ONLY the parameter init here, so seed0 vs seed1 get different but reproducible
    # starting points (a meaningful seed-control ceiling) without locking the data trajectory.
    torch.manual_seed(seed)
    sae = TopKSAE(d_model=cfg.n_embd, expansion_factor=expansion, k=k).to(device)
    opt = Adam(sae.parameters(), lr=3e-4)
    sched = make_sched(opt, WARMUP, TOTAL)

    dist_tag = "distA" if dist == "A" else f"dist_{shift}"
    tag = f"gpt_{layer_key}_{dist_tag}_seed{seed}"
    print(f"Training SAE: {tag} | fwd_batch={fwd_batch} steps_per_push={steps_per_push} "
          f"buffer={buffer_size}@{buffer_device}")
    step = 0
    while step < TOTAL:
        x = loader.next_batch()
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _ = model(x)
        if layer_key in manager.activations:
            buffer.push(manager.activations[layer_key])   # buffer handles device placement
        manager.activations.clear()

        if buffer.write_ptr >= MIN_BUFFER or buffer.is_full:
            # Run several train steps per collection so consumption (steps_per_push * 8192)
            # matches inflow. The frozen-GPT forward is the costly part; the SAE step is tiny,
            # so a high steps_per_push amortizes the forward and keeps the A100 busy.
            for _ in range(steps_per_push):
                batch = buffer.sample_shuffled_batch(8192)
                if batch.device != device:
                    batch = batch.to(device)
                loss, fvu = train_sae_step(sae, opt, batch)
                sched.step()
                if step % 100 == 0:
                    print(f"{tag} step {step} FVU {fvu:.3f}")
                step += 1
                if step % 5000 == 0:
                    torch.save({"sae": sae.export_state(),
                                "meta": {"model_type": "gpt", "layer_key": layer_key,
                                         "dist": dist, "shift": shift, "seed": seed,
                                         "d_model": cfg.n_embd, "expansion": expansion,
                                         "k": k}},
                                os.path.join(ckpt_dir, f"sae_{tag}_{step:06d}.pt"))
                if step >= TOTAL:
                    break
    # always write a final checkpoint at the exact stopping step
    torch.save({"sae": sae.export_state(),
                "meta": {"model_type": "gpt", "layer_key": layer_key,
                         "dist": dist, "shift": shift, "seed": seed,
                         "d_model": cfg.n_embd, "expansion": expansion, "k": k}},
               os.path.join(ckpt_dir, f"sae_{tag}_{step:06d}.pt"))
    manager.clear_hooks()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dist", choices=["A", "B"], required=True)
    p.add_argument("--shift", default="code",
                   help="ladder rung for dist B: wikipedia | code")
    p.add_argument("--layer", required=True, help='e.g. "layer_6_point_C"')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expansion", type=int, default=8)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--buffer_size", type=int, default=8_000_000,
                   help="activation buffer (vectors). 8M @ d=768 bf16 ~ 12GB. On an 80GB A100 "
                        "keep it on GPU (--buffer_device cuda) to remove host<->device copies.")
    p.add_argument("--buffer_device", default="cuda",
                   help="'cuda' = GPU-resident buffer (fast, default for A100); 'cpu' = pinned "
                        "host RAM if VRAM is tight.")
    p.add_argument("--steps_per_push", type=int, default=16,
                   help="SAE train steps per frozen-GPT forward pass. The forward is the "
                        "expensive part; the SAE step is tiny, so a high value amortizes it.")
    p.add_argument("--fwd_batch", type=int, default=128,
                   help="frozen-GPT forward batch (sequences). Larger fills the buffer faster "
                        "per forward; 128-256 is comfortable in 80GB for this model.")
    p.add_argument("--ckpt_dir", default="checkpoints",
                   help="directory to write SAE checkpoints into (created if missing)")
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
    run(a.dist, a.shift, a.layer, a.seed, paths, a.expansion, a.k,
        a.buffer_size, a.steps_per_push, a.fwd_batch, a.buffer_device, a.ckpt_dir)