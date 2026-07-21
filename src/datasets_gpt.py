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
GPT-only data loaders for a TWO-SHIFT severity design.

Reference distribution A is the model's pretraining distribution (FineWeb prose). The two
shifted distributions are chosen to bracket a severity range:

    SHIFTS = {
      "wikipedia": Wikipedia prose   (MILD shift  — well-edited English, topic change only;
                                       expect LOW activation-space severity, HIGH frac computational)
      "code"     : source code        (STRONG shift — different syntax + semantics + token stats;
                                       expect HIGH severity, LOWER frac computational)
    }

The two shifts are deliberately UNEQUAL in severity — that inequality is the independent
variable. The method's core prediction is a monotonic response: fraction-computational should
DROP as severity rises, and the features surviving the strong (code) shift should be a SUBSET
of those surviving the mild (wikipedia) shift (survivor nesting). analyze_gpt.py tests both.

Note: FineWeb is filtered web text and may already contain Wikipedia-like content, so the
wikipedia rung can be a very mild (low-severity) anchor. Report the measured MMD2 so this is
explicit rather than assumed.

Each entry is a pre-tokenized .npy shard directory (GPT-2 BPE, vocab 50304), same format as
edufineweb pipeline.
"""
import os
import glob
import numpy as np
import torch

# The two rungs. Keys are the --shift values; "A" is always the FineWeb prose reference.
SHIFTS = ["wikipedia", "code"]


class GPTTokenLoader:
    """Reads pre-tokenized .npy shards.

    shuffle_seed: if given, shuffles shard ORDER and uses a randomized within-shard start
    offset, so two runs over the same corpus traverse it differently. This (together with the
    buffer's independent sampling RNG) prevents same-init-seed runs from replaying an identical
    data trajectory and collapsing to the same dictionary.
    """
    def __init__(self, data_dir, pattern, block_size=1024, batch_size=32, device="cuda",
                 shuffle_seed=None):
        self.T, self.B, self.device = block_size, batch_size, device
        self.shards = sorted(glob.glob(os.path.join(data_dir, pattern)))
        assert self.shards, f"no shards matched {data_dir}/{pattern}"
        self._rng = np.random.default_rng(shuffle_seed)
        if shuffle_seed is not None:
            self._rng.shuffle(self.shards)
        self.si, self.ptr, self.tokens = 0, 0, None
        self._load()

    def _load(self):
        self.tokens = np.load(self.shards[self.si], mmap_mode="r")
        # randomized start offset within the shard so the batch grid differs across runs
        span = self.B * self.T + 1
        if len(self.tokens) > span * 2:
            self.ptr = int(self._rng.integers(0, len(self.tokens) - span))
        else:
            self.ptr = 0

    def next_batch(self):
        B, T = self.B, self.T
        if self.ptr + B * T + 1 >= len(self.tokens):
            self.si = (self.si + 1) % len(self.shards)
            self._load()
        chunk = self.tokens[self.ptr: self.ptr + B * T + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64)).view(B, T)
        self.ptr += B * T
        return x.to(self.device)


def build_loader(dist, shift, paths, device="cuda", shuffle_seed=None):
    """
    dist == 'A' -> FineWeb prose reference. dist == 'B' -> the chosen `shift` rung.
    shuffle_seed makes each run traverse its corpus in a different order (see GPTTokenLoader).
    """
    if dist == "A":
        return GPTTokenLoader(paths["prose_dir"], paths["prose_pattern"], device=device,
                              shuffle_seed=shuffle_seed)
    assert shift in SHIFTS, f"shift must be one of {SHIFTS}"
    return GPTTokenLoader(paths[f"{shift}_dir"], paths[f"{shift}_pattern"], device=device,
                          shuffle_seed=shuffle_seed)