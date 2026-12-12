"""Figures from results/summary.csv (run collect.py first).

  results/fig_pareto.png : new-task accuracy vs prior-task average, Pareto frontier per family
  results/fig_kl.png     : forward KL(pi0||pi) on GSM8K vs change in prior-task average,
                           with a quadratic fit across all methods (the paper's "KL law")
Usage: python plot.py [--families grpo,sft_teacher7b,...]
"""
import argparse
import csv
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--families", default=None, help="comma list to include (default: all)")
p.add_argument("--suffix", default="")
args = p.parse_args()

rows = list(csv.DictReader(open("results/summary.csv")))
num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None


def family(run):
    return "base" if run == "base" else re.sub(r"_lr[^/]*", "", run.split("/")[0])


groups = defaultdict(list)
for r in rows:
    f = family(r["run"])
    if args.families and f != "base" and f not in args.families.split(","):
        continue
    groups[f].append(r)
base = groups.pop("base")[0]
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
style = {f: colors[i % len(colors)] for i, f in enumerate(sorted(groups))}


def frontier(pts):
    """Upper-right Pareto envelope: no other point is better on both axes."""
    pts = sorted(pts, key=lambda t: -t[0])
    out, best_y = [], -1e9
    for x, y in pts:
        if y > best_y:
            out.append((x, y))
            best_y = y
    return sorted(out)


# Pareto plot
fig, ax = plt.subplots(figsize=(6.5, 4.8))
bx, by = num(base, "gsm8k"), num(base, "prior_avg")
ax.scatter([bx * 100], [by * 100], marker="*", s=180, color="black", zorder=5, label="base")
for f, rs in sorted(groups.items()):
    pts = [(num(r, "gsm8k"), num(r, "prior_avg"), num(r, "prior_lo"), num(r, "prior_hi"))
           for r in rs if num(r, "gsm8k") is not None and num(r, "prior_avg") is not None]
    if not pts:
        continue
    x = np.array([t[0] for t in pts]) * 100
    y = np.array([t[1] for t in pts]) * 100
    err = np.array([[t[1] - (by + t[2]), (by + t[3]) - t[1]] for t in pts]).T * 100
    ax.errorbar(x, y, yerr=err, fmt="o", ms=4, alpha=0.45, color=style[f], elinewidth=0.8)
    fr = frontier(list(zip(x, y)) + [(bx * 100, by * 100)])
    ax.plot(*zip(*fr), "-", color=style[f], lw=2, label=f)
ax.set_xlabel("GSM8K test accuracy (%)")
ax.set_ylabel("Prior-task average (%)")
ax.set_title("Learning vs forgetting (Qwen2.5-0.5B-Instruct)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"results/fig_pareto{args.suffix}.png", dpi=150)

# KL law plot
fig, ax = plt.subplots(figsize=(6.5, 4.8))
allx, ally = [0.0], [0.0]
for f, rs in sorted(groups.items()):
    pts = [(num(r, "fwd_kl"), num(r, "prior_delta")) for r in rs
           if num(r, "fwd_kl") is not None and num(r, "prior_delta") is not None]
    if not pts:
        continue
    x, y = np.array(pts).T
    ax.scatter(x, y * 100, s=22, color=style[f], label=f, alpha=0.8)
    allx += list(x)
    ally += list(y * 100)
allx, ally = np.array(allx), np.array(ally)
if len(allx) >= 4:
    coef = np.polyfit(allx, ally, 2)
    pred = np.polyval(coef, allx)
    r2 = 1 - ((ally - pred) ** 2).sum() / ((ally - ally.mean()) ** 2).sum()
    xs = np.linspace(0, allx.max() * 1.05, 100)
    ax.plot(xs, np.polyval(coef, xs), "k--", lw=1, label=f"quadratic fit, R²={r2:.2f}")
ax.axhline(0, color="gray", lw=0.6)
ax.set_xlabel("Forward KL(π₀‖π) on GSM8K prompts (nats / response)")
ax.set_ylabel("Change in prior-task average (points)")
ax.set_title("Forgetting vs KL to the base model")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"results/fig_kl{args.suffix}.png", dpi=150)
print("wrote results/fig_pareto.png results/fig_kl.png")
