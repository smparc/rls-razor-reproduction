"""LLM figures in the paper's format, from results/summary.csv.

  fig2_pareto.png   GSM8K accuracy vs prior-task average, Pareto-filtered (within 2 points of the
                    frontier) with an exponential fit, as in App. B.1 (paper Fig. 2)
  fig11_kl.png      prior-task average vs forward KL on GSM8K prompts, per token and per response,
                    with a pooled quadratic fit (paper Fig. 11)
  fig4_algos.png    GRPO / 1-0 REINFORCE / SFT / SimPO: accuracy vs KL and trade-off (paper Fig. 4)
  fig7_cka.png      CKNNA similarity to the base model vs training progress (paper Fig. 7)
  table1_llm.json   quadratic-fit R^2 of forgetting for each candidate predictor (paper Table 1)

Example:
  python paper_figs.py --csv results/summary.csv --out results/paper_figs
"""
import argparse
import csv
import json
import os

import numpy as np

TASK = os.environ.get("TASK", "gsm8k")          # TASK=chem reads results_chem/
R = "results" if TASK == "gsm8k" else f"results_{TASK}"
R = os.environ.get("RESULTS_DIR", R)          # e.g. results_chem_s1 for the second training seed
ACC = "gsm8k" if TASK == "gsm8k" else TASK
TN = {"gsm8k": "GSM8K", "chem": "Chemistry L3"}[TASK]
p = argparse.ArgumentParser()
p.add_argument("--csv", default=f"{R}/summary.csv")
p.add_argument("--out", default=f"{R}/paper_figs")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


rows = list(csv.DictReader(open(args.csv)))
for r in rows:
    for k in list(r):
        if k not in ("run", "method", "data"):
            r[k] = num(r[k])
base = next(r for r in rows if r["run"] == "base")


def group(run):
    r = run.split("/")[0]
    if r == "base":
        return None
    if any(k in r for k in ("noise", "flip", "mix")):
        return None                       # noise and mixing studies are reported separately
    if r.startswith("grpo"):
        return "GRPO"
    if r.startswith("reinforce01"):
        return "1-0 REINFORCE"
    if r.startswith("simpo"):
        return "SimPO"
    if r.startswith("sft_self"):
        return "SFT (own answers)"         # Q1, not part of the Fig. 2 SFT frontier
    if r.startswith("sft_rldistill"):
        return "SFT (RL outputs)"          # Fig. 9 analogue, not part of the Fig. 2 SFT frontier
    return "SFT"


def source(run):
    r = run.split("/")[0]
    for k in ("r1distill", "rldistill", "teacher7b", "human", "self"):
        if k in r:
            return k
    return "other"


COL = {"GRPO": "#e5484d", "1-0 REINFORCE": "#f5a524", "SFT": "#3e63dd", "SimPO": "#30a46c",
       "SFT (own answers)": "#7c8db5", "SFT (RL outputs)": "#8e4ec6"}
EXTRA = ("SFT (own answers)", "SFT (RL outputs)")
MARK = {"teacher7b": "o", "human": "s", "self": "^", "r1distill": "D", "rldistill": "v", "other": "x"}
pts = [r for r in rows if group(r["run"]) and not np.isnan(r["gsm8k"]) and not np.isnan(r["prior_avg"])]


def pareto_filter(xs, ys, tol=0.02):
    """Keep points within tol (prior-score units) of the upper-right frontier."""
    keep = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        front = max(yy for xx, yy in zip(xs, ys) if xx >= x)
        if front - y <= tol:
            keep.append(i)
    return keep


def exp_fit(x, y):
    f = lambda t, a, b, c: a - b * np.exp(c * t)
    try:
        prm, _ = curve_fit(f, x, y, p0=[max(y), 1e-4, 10.0], maxfev=20000)
        return lambda t: f(t, *prm)
    except Exception:
        c = np.polyfit(x, y, 1)
        return lambda t: np.polyval(c, t)


def tradeoff(ax, groups):
    for g in groups:
        rr = [r for r in pts if group(r["run"]) == g]
        if not rr:
            continue
        xs = np.array([base["gsm8k"]] + [r["gsm8k"] for r in rr])
        ys = np.array([base["prior_avg"]] + [r["prior_avg"] for r in rr])
        for r in rr:
            ax.scatter(r["gsm8k"] * 100, r["prior_avg"] * 100, s=18, alpha=0.35, color=COL[g],
                       marker=MARK[source(r["run"])] if g == "SFT" else "o")
        k = pareto_filter(xs, ys)
        xk, yk = xs[k], ys[k]
        ax.scatter(xk * 100, yk * 100, s=30, color=COL[g], edgecolor="k", lw=0.5)
        if len(k) >= 3:
            fit = exp_fit(xk, yk)
            t = np.linspace(xk.min(), xk.max(), 100)
            ax.plot(t * 100, fit(t) * 100, "--", color=COL[g], lw=2, label=g)
        else:
            ax.plot(np.sort(xk) * 100, yk[np.argsort(xk)] * 100, "--", color=COL[g], lw=2, label=g)
    ax.scatter(base["gsm8k"] * 100, base["prior_avg"] * 100, marker="*", s=200, color="k", label="base", zorder=5)
    ax.set(xlabel=f"{TN} test accuracy (%)", ylabel="Avg. score on previous tasks (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


# Fig. 2
fig, ax = plt.subplots(figsize=(6, 4.5))
tradeoff(ax, ["GRPO", "SFT"])
for g, m in zip(EXTRA, ("^", "v")):
    rr = [r for r in pts if group(r["run"]) == g]
    if not rr:  # no such runs on this task: keep it out of the legend
        continue
    ax.scatter([r["gsm8k"] * 100 for r in rr], [r["prior_avg"] * 100 for r in rr], s=36, marker=m,
               facecolor="none", edgecolor=COL[g], lw=1.4, label=f"{g} (not in frontier)")
ax.set_title("RL vs SFT, Pareto-filtered (paper Fig. 2 protocol)")
for s, m in MARK.items():
    if s in ("teacher7b", "human", "r1distill") and any(source(r["run"]) == s and group(r["run"]) == "SFT" for r in pts):
        ax.scatter([], [], marker=m, color="gray", label=f"SFT data: {s}")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{args.out}/fig2_pareto.png", dpi=150)


# Fig. 11
def r2_quad(x, y):
    c = np.polyfit(x, y, 2)
    return 1 - ((y - np.polyval(c, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()


kl_pts = [r for r in pts if group(r["run"]) in ("GRPO", "SFT") + EXTRA and not np.isnan(r["fwd_kl"])]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
fits = {}
for ax, key, lab in [(axs[0], "fwd_tok_kl", "Forward KL per token (nats)"),
                     (axs[1], "fwd_kl", "Forward KL per response (nats)")]:
    x = np.array([0.0] + [r[key] for r in kl_pts])
    y = np.array([base["prior_avg"]] + [r["prior_avg"] for r in kl_pts]) * 100
    fits[key] = r2_quad(x, y)
    for g in ("GRPO", "SFT") + EXTRA:
        rr = [r for r in kl_pts if group(r["run"]) == g]
        if not rr:
            continue
        ax.scatter([r[key] for r in rr], [r["prior_avg"] * 100 for r in rr], s=20, alpha=0.8, color=COL[g], label=g)
    c = np.polyfit(x, y, 2)
    fits[key + "_vertex"], fits[key + "_xmax"], fits[key + "_n"] = float(-c[1] / (2 * c[0])), float(x.max()), len(x)
    t = np.linspace(0, x.max(), 100)
    ax.plot(t, np.polyval(c, t), "k--", lw=1, label=f"quadratic fit, R$^2$={fits[key]:.2f}")
    ax.set(xlabel=lab, ylabel="Avg. score on previous tasks (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Forgetting vs KL on the new task (paper Fig. 11: pooled R$^2$=0.71)")
fig.tight_layout()
fig.savefig(f"{args.out}/fig11_kl.png", dpi=150)

# Fig. 4
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for g in ("GRPO", "1-0 REINFORCE", "SFT", "SimPO"):
    rr = [r for r in pts if group(r["run"]) == g and not np.isnan(r["fwd_tok_kl"])]
    axs[0].scatter([r["fwd_tok_kl"] for r in rr], [r["gsm8k"] * 100 for r in rr], s=20, color=COL[g], label=g)
axs[0].set(xlabel=f"Forward KL per token on {TN} (nats, log scale)", ylabel=f"{TN} test accuracy (%)", xscale="log")
axs[0].grid(alpha=0.3)
axs[0].legend(fontsize=8)
tradeoff(axs[1], ["GRPO", "1-0 REINFORCE", "SFT", "SimPO"])
fig.suptitle("On-policy vs offline, with vs without negatives (paper Fig. 4)")
fig.tight_layout()
fig.savefig(f"{args.out}/fig4_algos.png", dpi=150)

# Fig. 7
cka_pts = [r for r in pts if not np.isnan(r.get("cknna", np.nan))]
if cka_pts:
    fig, ax = plt.subplots(figsize=(6, 4.3))
    for g in ("GRPO", "1-0 REINFORCE", "SFT", "SimPO", "SFT (RL outputs)"):
        rr = [r for r in cka_pts if group(r["run"]) == g]
        if rr:
            ax.scatter([r["gsm8k"] * 100 for r in rr], [r["cknna"] for r in rr], s=22, color=COL[g], label=g)
    ax.axvline(base["gsm8k"] * 100, color="k", lw=0.8, ls=":")
    ax.text(base["gsm8k"] * 100, ax.get_ylim()[0], " base accuracy", fontsize=7, va="bottom")
    ax.set(xlabel=f"{TN} test accuracy (%)", ylabel="CKNNA similarity to base (Wikipedia)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Representation drift (paper Fig. 7)")
    fig.tight_layout()
    fig.savefig(f"{args.out}/fig7_cka.png", dpi=150)

# Table 1 (LLM)
table = {}
cand = {"fwd_kl": f"forward KL / response ({TN})", "fwd_tok_kl": f"forward KL / token ({TN})",
        "rev_kl": f"reverse KL / response ({TN})",
        "ref_kl": f"forward KL / response ({TN} reference solutions)",
        "ref_tok_kl": f"forward KL / token ({TN} reference solutions)", "gen_kl": "forward KL / response (general chat)",
        "cknna": "CKNNA to base (Wikipedia)", "w_l1": "weight change L1", "w_l2": "weight change L2"}
rng = np.random.default_rng(0)
allp = [r for r in rows if group(r["run"]) or any(k in r["run"] for k in ("noise", "flip", "mix"))]
for key, lab in cand.items():
    rr = [r for r in allp if not np.isnan(r.get(key, np.nan)) and r["run"] != "base"]
    if len(rr) < 8:
        continue
    x = np.array([r[key] for r in rr])
    y = np.array([r["prior_avg"] for r in rr])
    boots = [r2_quad(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(500))]
    within = {g: r2_quad(np.array([r[key] for r in rr if group(r["run"]) == g]),
                         np.array([r["prior_avg"] for r in rr if group(r["run"]) == g]))
              for g in ("GRPO", "SFT") if sum(group(r["run"]) == g for r in rr) >= 5}
    table[lab] = {"r2_pooled": round(float(r2_quad(x, y)), 3), "se": round(float(np.std(boots)), 3),
                  "n": len(rr), **{f"r2_{g}": round(float(v), 3) for g, v in within.items()}}
json.dump(table, open(f"{args.out}/table1_llm.json", "w"), indent=2)
print(json.dumps({"fig11_r2": fits, "table1": table}, indent=1))
