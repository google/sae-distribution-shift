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

import threading
import torch
import torch.nn as nn
from typing import Dict, Callable

class ActivationHookManager:
    def __init__(self):
        # In-memory storage or pointer to our streaming buffer
        self.activations: Dict[str, torch.Tensor] = {}
        self.hooks = []

    def _create_hook(self, layer_idx: int, point_label: str) -> Callable:
        def hook_fn(module, input, output):
            # Point C might return a tuple or a tensor; handle safely
            tensor = output[0] if isinstance(output, tuple) else output
            
            # Cast to BFloat16 only for efficient CPU transfer and storage.
            # The buffer stores bf16; train_sae_step uplifts to float32 before use.
            # Shape: [Batch * Seq_Len, d_model]
            flattened = tensor.detach().to(dtype=torch.bfloat16).view(-1, tensor.size(-1))
            
            key = f"layer_{layer_idx}_point_{point_label}"
            self.activations[key] = flattened
        return hook_fn

    # Separate pre-hook for Point A (residual stream input).
    # register_forward_hook fires on the block OUTPUT. To capture the residual
    # stream going INTO the block (true pre-MHA state), a pre-hook is required.
    def _create_pre_hook(self, layer_idx: int, point_label: str) -> Callable:
        def pre_hook_fn(module, input):
            # input is a tuple; first element is the residual stream tensor
            tensor = input[0] if isinstance(input, tuple) else input
            flattened = tensor.detach().to(dtype=torch.bfloat16).view(-1, tensor.size(-1))
            key = f"layer_{layer_idx}_point_{point_label}"
            self.activations[key] = flattened
        return pre_hook_fn

    def register_model_hooks(self, model: nn.Module, model_type: str = "language"):
        """
        Registers hooks at Point A (Pre-MHA), Point B (Post-MHA Proj), and Point C (Mid-MLP).
        """
        blocks = model.transformer.h 
        
        for idx, block in enumerate(blocks):
            # Point A: It must use a pre-hook to capture the residual stream
            # entering the block, not the block's output. The original code used
            # register_forward_hook on the block, which captured the post-block
            # output — identical to the next layer's Point A, not this layer's.
            hook_A = block.register_forward_pre_hook(self._create_pre_hook(idx, "A"))
            # Point B: Attention projection output (unchanged — forward hook is correct here)
            hook_B = block.attn.c_proj.register_forward_hook(self._create_hook(idx, "B"))
            # Point C: MLP projection output (unchanged)
            hook_C = block.mlp.c_proj.register_forward_hook(self._create_hook(idx, "C"))
            self.hooks.extend([hook_A, hook_B, hook_C])

    def clear_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.activations.clear()

class AsynchronousActivationBuffer:
    def __init__(self, max_size: int = 8_000_000, d_model: int = 768, device: str = "cpu",
                 sample_seed: int = None):
        """
        Circular storage buffer. On an 80GB A100, set device="cuda" to keep the whole buffer
        in VRAM (8M @ d=768 bf16 ~ 12GB) and eliminate every host<->device copy in the hot
        loop — push() takes a GPU tensor directly, sample() returns a GPU tensor. On CPU it
        uses pinned memory for fast transfers.

        sample_seed: seed for the INDEPENDENT sampling RNG. Crucially this is decoupled from
        torch's global seed so that the batch-sampling trajectory is NOT locked to the run's
        init seed. If two runs shared the global seed, they would otherwise replay the exact
        same index sequence for every step and converge to near-identical dictionaries
        regardless of the input data — which makes cross-distribution matching meaningless.
        Pass a distinct value per run (e.g. derived from time) so each run samples its own data.
        """
        self.max_size = max_size
        self.d_model = d_model
        self.device = device

        if device == "cpu":
            self.storage = torch.empty((max_size, d_model), dtype=torch.bfloat16,
                                       pin_memory=True)
        else:
            self.storage = torch.empty((max_size, d_model), dtype=torch.bfloat16,
                                       device=device)
        self.write_ptr = 0
        self.lock = threading.Lock()
        self.is_full = False
        self._warned_wrap = False
        # Independent generator on the buffer's device; not tied to the global RNG.
        if sample_seed is None:
            import time
            sample_seed = int(time.time_ns() % (2**31))
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(sample_seed)

    def push(self, tensor: torch.Tensor):
        tensor = tensor.to(self.storage.device, non_blocking=True)
        with self.lock:
            n_vectors = tensor.size(0)
            if self.write_ptr + n_vectors <= self.max_size:
                self.storage[self.write_ptr : self.write_ptr + n_vectors] = tensor
                self.write_ptr += n_vectors
            else:
                if not self._warned_wrap:
                    print(
                        f"[AsynchronousActivationBuffer] note: buffer first wrap "
                        f"(max_size={self.max_size}). This is normal; raise max_size if wraps "
                        f"are very frequent and we want a more decorrelated sample window."
                    )
                    self._warned_wrap = True
                overflow = (self.write_ptr + n_vectors) - self.max_size
                fit_size = n_vectors - overflow
                
                self.storage[self.write_ptr : self.max_size] = tensor[:fit_size]
                self.storage[0:overflow] = tensor[fit_size:]
                self.write_ptr = overflow
                self.is_full = True

    def sample_shuffled_batch(self, batch_size: int) -> torch.Tensor:
        """
        Returns a randomized, decorrelated slice of hidden states for the SAE training loop.
        Returned tensor is bfloat16 on the buffer's device; callers cast to float32.
        """
        with self.lock:
            upper_bound = self.max_size if self.is_full else self.write_ptr
            indices = torch.randint(0, upper_bound, (batch_size,),
                                    device=self.storage.device, generator=self._gen)

        # Tensor gather happens outside the lock
        return self.storage[indices]