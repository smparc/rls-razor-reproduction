"""Paired bootstrap for MNIST Table 1: is forward KL's quadratic R^2 higher than each alternative's?
Resamples (run, checkpoint) rows, refits every predictor on the same resample.

Example:
  python table1_paired.py results_mnist_pt5/rows.jsonl
"""
import json
import sys

import numpy as np

METHODS = ["grpo", "grpo_kl", "sft1", "sft2", "oracle"]
VARS = ["kl_fwd", "kl_rev", "tv", "dist_l2", "w_l1", "w_fisher_l2", "w_spectral", "act_l1", "act_l2",
        "act_l1_h1", "act_l2_h1", "act_l1_h2", "act_l2_h2"]


def r2(x, y):
    c = np.polyfit(x, y, 2)
    return 1 - ((y - np.polyval(c, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()


for path in sys.argv[1:]:
    rows = [r for r in map(json.loads, open(path)) if r["method"] in METHODS]
    y = np.array([r["prior_acc"] for r in rows])
    X = {v: np.array([r[v] for r in rows]) for v in VARS if all(v in r for r in rows)}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    boot = {v: np.array([r2(x[i], y[i]) for i in idx]) for v, x in X.items()}
    print(f"== {path}  (n={len(y)})")
    for v in sorted(X, key=lambda v: -r2(X[v], y)):
        d = boot["kl_fwd"] - boot[v]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  {v:11s} R2={r2(X[v], y):.3f}   KL minus this: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
              + ("" if v == "kl_fwd" else ("  KL better" if lo > 0 else ("  this better" if hi < 0 else "  tie"))))
