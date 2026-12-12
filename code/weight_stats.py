"""Weight-level change statistics of each checkpoint vs the base model (paper Sec. 6).

Per checkpoint: L1 and L2 norm of the update, fraction of parameters left exactly unchanged
(update sparsity), and for the attention/MLP matrices of every 4th layer the spectral norm and
numerical rank of the update. Training kept fp32 master weights, so the paper predicts dense,
full-rank updates for both SFT and RL (their sparsity came from bf16 rounding). CPU only.

Example:
  python weight_stats.py runs/*/checkpoint-*
"""
import glob
import json
import os
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from common import MODEL_ID

torch.set_num_threads(4)


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    out = {}
    for f in files:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                out[k] = s.get_tensor(k).float()
    return out


base = load(snapshot_download(MODEL_ID))
MATS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
for ck in sys.argv[1:]:
    run, name = ck.rstrip("/").split("/")[-2:]
    out = f"results/{run}/{name}/weights.json"
    if os.path.exists(out):
        continue
    w = load(ck)
    l1 = l2sq = n = n_same = 0.0
    spec, ranks = [], []
    for k, b in base.items():
        if k not in w:            # tied lm_head is not stored separately
            continue
        d = w[k] - b
        l1 += d.abs().sum().item()
        l2sq += (d * d).sum().item()
        n += d.numel()
        n_same += (d == 0).sum().item()
        parts = k.split(".")
        if d.dim() == 2 and any(m in k for m in MATS) and "layers" in parts and int(parts[parts.index("layers") + 1]) % 4 == 0:
            sv = torch.linalg.svdvals(d)
            spec.append(sv[0].item())
            ranks.append(((sv > sv[0] * 1e-3).sum().item(), min(d.shape)))
    res = {"l1": l1, "l2": l2sq ** 0.5, "frac_unchanged": n_same / n, "n_params": n,
           "spectral_norm_mean": sum(spec) / len(spec), "spectral_norm_max": max(spec),
           "rank_frac_mean": sum(r / m for r, m in ranks) / len(ranks)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(ck, json.dumps(res), flush=True)
