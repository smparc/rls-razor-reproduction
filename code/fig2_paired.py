"""Matched-accuracy comparisons with paired item-level bootstrap CIs (Fig. 2, Fig. 4, Fig. 9, Q1).

Matching rule, fixed before looking at the pairs: for each checkpoint of the comparison group, take the
checkpoint of the reference group with the closest GSM8K greedy accuracy, and keep the pair if the two
accuracies are within --tol (default 2 points). Every kept pair is reported.

For each pair: d_prior = prior_avg(A) - prior_avg(B) and d_gsm = GSM8K(A) - GSM8K(B), with 95% CIs from
a paired bootstrap (the same resampled items for both models, within each benchmark; prior_avg is the
unweighted mean of the six benchmark scores, as in collect.py). The pooled row averages d_prior over
all kept pairs of a comparison, inside the same bootstrap.

Groups (runs with noise/flip/mix in the name are excluded; they answer Q2/Q3):
  RL    grpo_lr*                         GRPO, every LR and seed
  SFT   sft_teacher7b*, sft_human*, sft_r1distill*   SFT on a fixed dataset, every LR/schedule/seed
  R01   reinforce01*                     on-policy, no negatives (Fig. 4)
  SIMPO simpo*                           offline, with negatives (Fig. 4)
  SELF  sft_self_lr*                     SFT on the model's own correct answers (Q1)
  RLD   sft_rldistill*                   SFT on an RL model's correct answers (Fig. 9)
"""
import argparse
import glob
import json
import os
import re

import numpy as np

METRIC = {"hellaswag": "acc_norm", "winogrande": "acc", "truthfulqa_mc2": "acc",
          "mmlu": "acc", "humaneval": "pass@1", "ifeval": "prompt_level_strict_acc"}
TASKS = list(METRIC)

TASK = os.environ.get("TASK", "gsm8k")          # TASK=chem reads results_chem/
R = "results" if TASK == "gsm8k" else f"results_{TASK}"
R = os.environ.get("RESULTS_DIR", R)          # e.g. results_chem_s1 for the second training seed
ACC = "gsm8k" if TASK == "gsm8k" else TASK
TN = {"gsm8k": "GSM8K", "chem": "Chemistry L3"}[TASK]
p = argparse.ArgumentParser()
p.add_argument("--tol", type=float, default=0.02)
p.add_argument("--B", type=int, default=2000)
p.add_argument("--out", default=f"{R}/matched_pairs.json")
args = p.parse_args()
rng = np.random.default_rng(0)


def group(run):
    if re.search(r"noise|flip|mix", run):
        return None
    for g, pat in [("RL", r"grpo_lr"), ("SFT", r"sft_(teacher7b|human|r1distill)"), ("R01", r"reinforce01"),
                   ("SIMPO", r"simpo"), ("SELF", r"sft_self_lr"), ("RLD", r"sft_rldistill")]:
        if re.match(pat, run):
            return g
    return None


def load(fdir, gdir):
    if not os.path.exists(os.path.join(fdir, "summary.json")) or not os.path.exists(os.path.join(gdir, "records.jsonl")):
        return None
    items = {}
    for t, m in METRIC.items():
        rows = sorted((json.loads(l) for l in open(os.path.join(fdir, f"{t}_samples.jsonl"))),
                      key=lambda r: (r["task"], r["doc_id"]))
        items[t] = np.array([float(r[m]) for r in rows])
    g = np.array([json.loads(l)["acc"] for l in open(os.path.join(gdir, "records.jsonl"))], dtype=float)
    return {"f": items, "g": g, "gsm8k": g.mean(), "prior": np.mean([items[t].mean() for t in TASKS])}


models = {"base": load("results/base/forget_fast_seed0",
                       "results/base/gsm8k_greedy_seed0" if TASK == "gsm8k" else f"{R}/base/{ACC}")}
groups = {"base": "BASE"}
for d in sorted(glob.glob(f"{R}/*/checkpoint-*")):
    run = d.split("/")[1]
    g = group(run)
    m = load(os.path.join(d, "forget"), os.path.join(d, ACC)) if g else None
    if m:
        name = f"{run}/{d.split('/')[2]}"
        models[name], groups[name] = m, g

sizes = {t: len(models["base"]["f"][t]) for t in TASKS}
ng = len(models["base"]["g"])
for n, m in models.items():
    assert all(len(m["f"][t]) == sizes[t] for t in TASKS) and len(m["g"]) == ng, n


def matched(comp, ref):
    out = []
    for a in (n for n in models if groups[n] == comp):
        refs = [n for n in models if groups[n] == ref]
        b = min(refs, key=lambda n: abs(models[n]["gsm8k"] - models[a]["gsm8k"]))
        if abs(models[b]["gsm8k"] - models[a]["gsm8k"]) <= args.tol:
            out.append((a, b))
    return out


comparisons = {
    "Fig2: SFT ckpt vs nearest-accuracy GRPO (GRPO - SFT)": [(b, a) for a, b in matched("SFT", "RL")],
    "Fig4: 1-0 REINFORCE vs nearest-accuracy SFT (R01 - SFT)": matched("R01", "SFT"),
    "Fig4: SimPO vs nearest-accuracy SFT (SimPO - SFT)": matched("SIMPO", "SFT"),
    "Q1: self-SFT vs nearest-accuracy GRPO (SELF - GRPO)": matched("SELF", "RL"),
    "Q1: self-SFT vs nearest-accuracy SFT (SELF - SFT)": matched("SELF", "SFT"),
    "Fig9: student vs its RL teacher (RLD - teacher)": [(n, "grpo_lr3e-6/checkpoint-200") for n in models
                                                        if groups[n] == "RLD"],
    "vs base (ckpt - base)": [(n, "base") for n in models if groups[n] in ("RLD", "R01", "SELF")],
}



def once(prs):
    """Subset in which no checkpoint appears twice (closest accuracies kept first), so that no model is
    counted more than once in the pooled estimate."""
    used, keep = set(), []
    for a, b in sorted(prs, key=lambda pr: (abs(models[pr[0]]["gsm8k"] - models[pr[1]]["gsm8k"]), pr)):
        if a not in used and b not in used:
            keep.append((a, b))
            used.update((a, b))
    return keep


for k in [k for k in comparisons if k.startswith(("Fig2", "Fig4: 1-0"))]:
    comparisons[k.replace(")", ", each checkpoint once)", 1)] = once(comparisons[k])

EXPLICIT = {k for k in comparisons if k.startswith(("Fig9", "vs base"))}  # fixed pairs, no matching
pairs = sorted({pr for v in comparisons.values() for pr in v})
stats = {pr: {"prior": [], "gsm": []} for pr in pairs}
pooled = {k: [] for k in comparisons}
for _ in range(args.B):
    fi = {t: rng.integers(0, sizes[t], sizes[t]) for t in TASKS}
    gi = rng.integers(0, ng, ng)
    rep = {}
    for a, b in pairs:
        A, Bm = models[a], models[b]
        dp = np.mean([A["f"][t][fi[t]].mean() - Bm["f"][t][fi[t]].mean() for t in TASKS])
        dg = A["g"][gi].mean() - Bm["g"][gi].mean()
        stats[(a, b)]["prior"].append(dp)
        stats[(a, b)]["gsm"].append(dg)
        rep[(a, b)] = dp
    for k, v in comparisons.items():
        if v:
            pooled[k].append(np.mean([rep[pr] for pr in v]))


def ci(x):
    return np.percentile(x, 2.5) * 100, np.percentile(x, 97.5) * 100


out = {}
for k, v in comparisons.items():
    how = "fixed pairs" if k in EXPLICIT else f"pairs within {args.tol*100:.0f} pts"
    print(f"\n== {k}   ({len(v)} {how})")
    print(f"{'A':44s} {'B':40s} {'gsmA':>6s} {'gsmB':>6s}  {'d_gsm [95% CI]':>22s}  {'d_prior [95% CI]':>22s}")
    rows = []
    for a, b in sorted(v, key=lambda pr: models[pr[0]]["gsm8k"]):
        A, Bm = models[a], models[b]
        dp, dg = (A["prior"] - Bm["prior"]) * 100, (A["gsm8k"] - Bm["gsm8k"]) * 100
        pl, ph = ci(stats[(a, b)]["prior"])
        gl, gh = ci(stats[(a, b)]["gsm"])
        flag = "*" if pl > 0 or ph < 0 else " "
        print(f"{a:44s} {b:40s} {A['gsm8k']*100:6.1f} {Bm['gsm8k']*100:6.1f}  {dg:+6.2f} [{gl:+6.2f},{gh:+6.2f}]  "
              f"{dp:+6.2f} [{pl:+6.2f},{ph:+6.2f}]{flag}")
        rows.append({"A": a, "B": b, "gsm_A": A["gsm8k"], "gsm_B": Bm["gsm8k"], "prior_A": A["prior"],
                     "prior_B": Bm["prior"], "d_gsm": dg, "d_gsm_ci": [gl, gh], "d_prior": dp, "d_prior_ci": [pl, ph]})
    if v and not k.startswith("vs base"):
        mean = np.mean([r["d_prior"] for r in rows])
        pl, ph = ci(pooled[k])
        print(f"{'POOLED mean d_prior':86s} {'':24s}{mean:+6.2f} [{pl:+6.2f},{ph:+6.2f}]")
        out[k] = {"pairs": rows, "pooled_d_prior": mean, "pooled_ci": [pl, ph]}
    else:
        out[k] = {"pairs": rows, "pooled_d_prior": None, "pooled_ci": None}
json.dump(out, open(args.out, "w"), indent=1)
print("\n* = 95% CI excludes 0. Units: percentage points. Wrote", args.out)
