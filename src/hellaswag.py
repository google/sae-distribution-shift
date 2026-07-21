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

import os
import json
import requests
import tiktoken
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GPT2LMHeadModel

# create local data cache directory
local_dir = "hellaswag_data"
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), local_dir)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

def download_file(url: str, fname: str, chunk_size=1024):
  resp = requests.get(url, stream=True)
  total = int(resp.headers.get("content-length", 0))
  with open(fname, "wb") as file, tqdm(
      desc=fname,
      total=total,
      unit="iB",
      unit_scale=True,
      unit_divisor=1024,
  ) as bar:
      for data in resp.iter_content(chunk_size=chunk_size):
        size = file.write(data)
        bar.update(size)
      
hellaswags = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}

# initialize the tokenizer
enc = tiktoken.get_encoding("gpt2")

def download(split):
  os.makedirs(DATA_CACHE_DIR, exist_ok=True)
  data_url = hellaswags[split]
  data_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
  if not os.path.exists(data_filename):
    print(f"Downloading {data_url} to {data_filename}...")
    download_file(data_url, data_filename)
  
def render_example(example):
  ctx = example["ctx"]
  label = example["label"]
  endings = example["endings"]

  data = {
      "label": label,
      "ctx_tokens": None, 
      "ending_tokens": [],
  }
  # Gather tokens and masks
  ctx_tokens = enc.encode(ctx)
  data["ctx_tokens"] = ctx_tokens
  tok_rows = []
  mask_rows = []
  for end in endings:
    end_tokens = enc.encode(" " + end) # note: prepending " " because GPT-2 tokenizer
    tok_rows.append(ctx_tokens + end_tokens)
    mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
    data["ending_tokens"].append(end_tokens)
  
  # pad to max length
  max_len = max(len(row) for row in tok_rows)
  tokens = torch.zeros((4, max_len), dtype=torch.long)
  mask = torch.zeros((4, max_len), dtype=torch.long)
  for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
    tokens[i, :len(tok_row)] = torch.tensor(tok_row)
    mask[i, :len(mask_row)] = torch.tensor(mask_row)
  
  return data, tokens, mask, label


def iterate_examples(split):
  # Number of examples are 10,042
  download(split)
  with open(os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl"), "r") as f:
    for line in f:
      example = json.loads(line)
      yield example
    

@torch.no_grad()
def evaluate(model_type, device):
  torch.set_float32_matmul_precision('high') # use tf32 for faster eval on A100
  model = GPT2LMHeadModel.from_pretrained(model_type)
  model.to(device)

  num_correct_norm = 0
  num_correct = 0
  num_total = 0
  for example in iterate_examples("val"):
    data, tokens, mask, label = render_example(example)
    tokens = tokens.to(device)
    mask = mask.to(device)

    # logit 
    logits = model(tokens).logits
    # evaluate the autoregressive lost at all positions
    shift_logits = (logits[..., :-1, :]).contiguous() # ... means all leading dimensions
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (where mask == 1), in each row
    shift_mask = (mask[..., 1:]).contiguous() # shift the mask to align with last prompt prediction
    # sum and divide by the number of 1s in the mask
    masked_shift_losses = shift_losses * shift_mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions
    # the one with the lowest loss should be the most likely
    pred = sum_loss.argmin().item()
    pred_norm = avg_loss.argmin().item()

    # accumulate stats 
    num_total += 1
    num_correct += int(pred == label)
    num_correct_norm += int(pred_norm == label)
    print(f"{num_total} acc_norm: {num_correct_norm} / {num_total} = {num_correct_norm / num_total:.4f}")

    # debug: print a few examples, and the losses in each case
    if num_total < 10:
      print("----")
      print(f"Context:\n {example['ctx']}")
      print(f"Endings:")
      for i, end in enumerate(example["endings"]):
        print(f"{i} (loss: {avg_loss[i].item():.4f}) {end}")
      print(f"predicted: {pred_norm}, actual: {label}") 
       
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", type=str, default="gpt2", help="the model type to use")
    parser.add_argument("-d", "--device", type=str, default="cuda", help="the device to use")
    args = parser.parse_args()
    evaluate(args.model_type, args.device)