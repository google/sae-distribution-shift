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

import torch
import torch.nn as nn
import torch.nn.functional as F

class TopKSAE(nn.Module):
    def __init__(self, d_model: int, expansion_factor: int, k: int, tie_weights: bool = True):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_model * expansion_factor
        self.k = k
        self.tie_weights = tie_weights

        # Encoder weights and bias
        self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(self.d_model, self.d_sae)))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae))

        # Decoder bias
        self.b_dec = nn.Parameter(torch.zeros(self.d_model))

        if tie_weights:
            # Weight tying: decoder = encoder.T. This is the fix for init-locked decoders.
            # Previously W_dec was an INDEPENDENT kaiming init, and with a large dictionary +
            # small k most features rarely activate, so most decoder rows received almost no
            # gradient and stayed frozen at their seeded init (~80% of rows near init). That
            # made cross-SAE matching measure SEED, not learned features. Tying makes each
            # decoder row inherit the encoder's gradient, so the dictionary is data-driven.
            self.W_dec = None  # computed from W_enc.T in forward
        else:
            self.W_dec = nn.Parameter(
                torch.nn.init.kaiming_uniform_(torch.empty(self.d_sae, self.d_model)))

    def _decoder(self):
        # [d_sae, d_model], unit-normed rows (decoder directions).
        W = self.W_enc.t() if self.tie_weights else self.W_dec
        return W / (W.norm(dim=1, keepdim=True) + 1e-8)

    def forward(self, x: torch.Tensor):
        # 1. Center input with decoder bias (standard dictionary-learning convention)
        x_centered = x - self.b_dec

        # 2. Project up.
        hidden = x_centered @ self.W_enc + self.b_enc

        # 3. Top-K sparsity
        topk_vals, topk_indices = torch.topk(hidden, self.k, dim=-1)
        z = torch.zeros_like(hidden)
        z.scatter_(-1, topk_indices, topk_vals)

        # 4. Reconstruct with the (tied or untied) unit-normed decoder
        x_hat = z @ self._decoder() + self.b_dec

        return x_hat, z
    
    def export_state(self):
        """State dict that ALWAYS contains a concrete unit-normed 'W_dec' [d_sae, d_model],
        whether tied or not, so all downstream code (matching/causal/severity) that reads
        ckpt['sae']['W_dec'] works regardless of tying."""
        sd = dict(self.state_dict())
        sd["W_dec"] = self._decoder().detach().cpu()
        return sd

def train_sae_step(sae: TopKSAE, optimizer: torch.optim.Optimizer, batch_x: torch.Tensor):
    # Ensure float32 for numerical stability regardless of what dtype the buffer held.
    batch_x = batch_x.float()

    optimizer.zero_grad()
    
    x_hat, z = sae(batch_x)
    
    # Loss is purely MSE for Top-K SAE
    mse_loss = F.mse_loss(x_hat, batch_x)
    
    mse_loss.backward()

    # stabilize large early-training gradients
    torch.nn.utils.clip_grad_norm_(sae.parameters(), max_norm=1.0)

    optimizer.step()
    
    with torch.no_grad():
        residual = x_hat.detach() - batch_x
        residual_variance = torch.var(residual, dim=0).sum()
        total_variance = torch.var(batch_x, dim=0).sum()
        fvu = residual_variance / (total_variance + 1e-8)
    
    return mse_loss.item(), fvu.item()