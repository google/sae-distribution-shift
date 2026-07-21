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
GPT loading and target-layer resolution, shared by training and evaluation.

Target keys follow ActivationHookManager convention: "layer_{idx}_point_{A|B|C}".
For causal validation we also need the MODULE whose output is that activation so we can
replace it during ablation.
"""
import sys
import torch
from gpt_train import GPT, GPTConfig

_main = sys.modules["__main__"]
for _name, _obj in (("GPT", GPT), ("GPTConfig", GPTConfig)):
    if not hasattr(_main, _name):
        setattr(_main, _name, _obj)


def load_gpt(device, ckpt_path="model_19072.pt"):
    cfg = GPTConfig()
    cfg.vocab_size = 50304
    model = GPT(cfg)
    # weights_only=False required: checkpoint pickles the GPTConfig object, not just tensors
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k.replace("_orig_mod.", "").replace("raw_model.", "").replace("module.", ""): v
          for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def parse_target_key(key):
    # "layer_6_point_C" -> (6, "C")
    parts = key.split("_")
    return int(parts[1]), parts[3]


def resolve_module(model, key):
    """Module whose forward output equals the activation at key (language model)."""
    idx, point = parse_target_key(key)
    block = model.transformer.h[idx]
    return {"A": block, "B": block.attn.c_proj, "C": block.mlp.c_proj}[point]