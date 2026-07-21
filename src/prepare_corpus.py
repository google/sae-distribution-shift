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
Tokenize a corpus into uint16 .npy shards (GPT-2 BPE), in the exact format the
gpt_compute deck loaders expect.

One script, three corpora — pick with --corpus:
    fineweb    -> edu_fineweb10B/edufineweb_{train,val}_NNNNNN.npy   (prose reference, dist A)
    wikipedia  -> wikipedia_tokens/wikipedia_{train,val}_NNNNNN.npy  (mild shift, dist B)
    code       -> code_tokens/code_{train,val}_NNNNNN.npy            (strong shift, dist B)

Notes for THIS experiment:
  * Filtering is kept minimal and identical across corpora (drop empty / very short docs only).
    Heavy per-corpus quality filtering would leak into the measured prose->X shift severity
    (MMD^2) and confound the result, so it is OFF by default. Change --min_chars deliberately.
  * We do NOT need 10B tokens for the shifted corpora; ~1-2B (a handful of shards) is plenty
    for SAE training. Use --max_shards to cap wikipedia / code.
"""
import os
import argparse
import multiprocessing as mp
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# corpus registry: (hf_name, hf_config, split, text_field, out_dir, file_prefix)
CORPORA = {
    "fineweb":   ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text",
                  "edu_fineweb10B", "edufineweb"),
    "wikipedia": ("wikimedia/wikipedia", "20231101.en", "train", "text",
                  "wikipedia_tokens", "wikipedia"),
    "code":      ("codeparrot/codeparrot-clean", None, "train", "content",
                  "code_tokens", "code"),
}

enc = tiktoken.get_encoding("gpt2")
EOT = enc._special_tokens["<|endoftext|>"]

# Worker config, set in each process via Pool initializer (spawn-safe; no closures).
_TEXT_FIELD = "text"
_MIN_CHARS = 0


def _init_worker(text_field, min_chars):
    global _TEXT_FIELD, _MIN_CHARS
    _TEXT_FIELD, _MIN_CHARS = text_field, min_chars


def tokenize(doc):
    text = (doc.get(_TEXT_FIELD) or "").strip()
    if len(text) < _MIN_CHARS:           # minimal, identical-across-corpora filter
        return None
    tokens = [EOT]
    tokens.extend(enc.encode_ordinary(text))
    arr = np.asarray(tokens)
    assert (0 <= arr).all() and (arr < 2 ** 16).all(), "token id too large for uint16"
    return arr.astype(np.uint16)


class ShardWriter:
    """Fills a fixed-size buffer and flushes complete shards. Handles docs of ANY size,
    including documents larger than one shard."""
    def __init__(self, out_dir, prefix, shard_size, max_shards=None):
        self.out_dir, self.prefix = out_dir, prefix
        self.shard_size, self.max_shards = shard_size, max_shards
        self.buf = np.empty((shard_size,), dtype=np.uint16)
        self.count, self.shard_index = 0, 0
        self.bar = None

    def _flush(self):
        split = "val" if self.shard_index == 0 else "train"   # first shard is val
        fname = os.path.join(self.out_dir, f"{self.prefix}_{split}_{self.shard_index:06d}")
        np.save(fname, self.buf[:self.count])                 # np.save appends .npy
        self.shard_index += 1
        self.count = 0
        if self.bar:
            self.bar.close(); self.bar = None

    def add(self, tokens):
        pos = 0
        while pos < len(tokens):
            if self.bar is None:
                self.bar = tqdm(total=self.shard_size, unit="tok",
                                desc=f"shard {self.shard_index}")
            space = self.shard_size - self.count
            take = min(space, len(tokens) - pos)
            self.buf[self.count:self.count + take] = tokens[pos:pos + take]
            self.count += take
            pos += take
            self.bar.update(take)
            if self.count == self.shard_size:
                self._flush()
                if self.max_shards and self.shard_index >= self.max_shards:
                    return False                              # signal: stop
        return True

    def finalize(self):
        if self.count > 0:
            self._flush()


def run(corpus, min_chars, max_shards, shard_size, streaming,
        hf_name, hf_config, text_field, parquet_branch):
    name, config, split, field, out_dir, prefix = CORPORA[corpus]
    hf_name = hf_name or name
    hf_config = hf_config if hf_config is not None else config
    text_field = text_field or field

    os.makedirs(out_dir, exist_ok=True)
    print(f"[{corpus}] {hf_name}:{hf_config} field='{text_field}' -> {out_dir}/{prefix}_*")

    dl_procs = max(1, (os.cpu_count() or 2) // 2)
    if parquet_branch:
        ds = load_dataset(hf_name, revision="refs/convert/parquet",
                          split=split, streaming=streaming)
    elif streaming:
        ds = load_dataset(hf_name, hf_config, split=split, streaming=True)
    else:
        ds = load_dataset(hf_name, hf_config, split=split, num_proc=dl_procs)
    tokenize_text_field = text_field
    writer = ShardWriter(out_dir, prefix, shard_size, max_shards)

    with mp.Pool(dl_procs, initializer=_init_worker,
                 initargs=(tokenize_text_field, min_chars)) as pool:
        for tokens in pool.imap(tokenize, ds, chunksize=16):
            if tokens is None:                                # filtered out
                continue
            if not writer.add(tokens):                        # hit max_shards
                break
    writer.finalize()
    print(f"[{corpus}] done: {writer.shard_index} shards in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", choices=list(CORPORA), required=True)
    p.add_argument("--min_chars", type=int, default=100,
                   help="drop docs shorter than this; keep identical across corpora")
    p.add_argument("--max_shards", type=int, default=None,
                   help="cap shard count (e.g. 20 ~ 2B tokens) for the shifted corpora")
    p.add_argument("--shard_size", type=int, default=int(1e8))   # 100M tokens/shard
    p.add_argument("--streaming", action="store_true",
                   help="stream instead of full download. Default OFF (full download is much "
                        "faster: workers stay saturated from local cache instead of waiting on "
                        "a single-threaded network iterator). Use --streaming only to cap a "
                        "corpus with --max_shards without downloading all of it.")
    # optional overrides if a dataset name/config/field differs in the environment
    p.add_argument("--hf_name", default=None)
    p.add_argument("--hf_config", default=None)
    p.add_argument("--text_field", default=None)
    p.add_argument("--parquet_branch", action="store_true",
                   help="force-load the dataset's auto-converted Parquet mirror "
                        "(revision refs/convert/parquet). Use if a dataset still trips the "
                        "'scripts no longer supported' error.")
    a = p.parse_args()
    run(a.corpus, a.min_chars, a.max_shards, a.shard_size, a.streaming,
        a.hf_name, a.hf_config, a.text_field, a.parquet_branch)