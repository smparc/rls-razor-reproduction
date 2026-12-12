"""Sensitivity of the LLM Table 1 / Fig. 11 fits to which checkpoints are pooled.

The pre-specified table (paper_figs.py) pools every checkpoint, including the noise/flip/mix studies and
SimPO runs whose policy collapsed (GSM8K 0-5%, KL 10-100x every other run), which can dominate a
quadratic fit. Reported here alongside it, with the subsets stated up front:
  all       every checkpoint (= paper_figs.py)
  fig11     GRPO + SFT only, no noise/flip/mix (= the set paper_figs.py uses for fig11_kl.png)
  fig11_ok  fig11 minus collapsed checkpoints (GSM8K < 30%)
  ok        every checkpoint minus collapsed ones
R^2 of a quadratic fit of prior_avg on the predictor; SE from 1000 bootstrap resamples of checkpoints;
d_vs_ref = paired-bootstrap difference R^2(predictor) - R^2(KL on GSM8K reference solutions, per token).
"""
import csv
import re

import numpy as np

import os
TASK = os.environ.get("TASK", "gsm8k")          # TASK=chem reads results_chem/
R = "results" if TASK == "gsm8k" else f"results_{TASK}"
R = os.environ.get("RESULTS_DIR", R)          # e.g. results_chem_s1 for the second training seed
ACC = "gsm8k" if TASK == "gsm8k" else TASK
TN = {"gsm8k": "GSM8K", "chem": "Chemistry L3"}[TASK]
rows = [r for r in csv.DictReader(open(f"{R}/summary.csv")) if r["run"] != "base"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def grp(run):
    r = run.split("/")[0]
    if re.search(r"noise|flip|mix", r):
        return "study"
    if r.startswith("grpo"):
        return "GRPO"
    if r.startswith("reinforce01"):
        return "R01"
    if r.startswith("simpo"):
        return "SimPO"
    return "SFT"


cand = {"fwd_tok_kl": f"fwd KL/token, {TN} samples", "fwd_kl": f"fwd KL/response, {TN} samples",
        "rev_kl": f"rev KL/response, {TN} samples", "ref_tok_kl": f"fwd KL/token, {TN} ref solutions",
        "ref_kl": f"fwd KL/response, {TN} ref solutions", "gen_kl": "fwd KL/response, general chat",
        "cknna": "CKNNA to base", "w_l1": "weight change L1", "w_l2": "weight change L2"}
cand = {k: v for k, v in cand.items() if any(not np.isnan(num(r.get(k))) for r in rows)}  # measured at all
subsets = {
    "all": lambda r: True,
    "fig11": lambda r: grp(r["run"]) in ("GRPO", "SFT"),
    "fig11_ok": lambda r: grp(r["run"]) in ("GRPO", "SFT") and num(r["gsm8k"]) >= 0.30,
    "ok": lambda r: num(r["gsm8k"]) >= 0.30,
}


def r2q(x, y):
    c = np.polyfit(x, y, 2)
    return 1 - ((y - np.polyval(c, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rng = np.random.default_rng(0)
for name, keep in subsets.items():
    rr = [r for r in rows if keep(r) and all(not np.isnan(num(r[k])) for k in list(cand) + ["prior_avg"])]
    n = len(rr)
    y = np.array([num(r["prior_avg"]) for r in rr])
    X = {k: np.array([num(r[k]) for r in rr]) for k in cand}
    idx = [rng.integers(0, n, n) for _ in range(1000)]
    boot = {k: np.array([r2q(X[k][i], y[i]) for i in idx]) for k in cand}
    counts = ", ".join("%s=%d" % (g, sum(grp(r["run"]) == g for r in rr)) for g in ("GRPO", "SFT", "R01", "SimPO", "study"))
    print(f"\n== subset {name}: n={n}   ({counts})")
    print(f"{'predictor':38s} {'R2':>6s} {'SE':>6s}   {'d_vs_ref [95% CI]':>22s}   R2_GRPO R2_SFT")
    for k, lab in sorted(cand.items(), key=lambda kv: -r2q(X[kv[0]], y)):
        d = boot[k] - boot["ref_tok_kl"]
        within = []
        for g in ("GRPO", "SFT"):
            m = np.array([grp(r["run"]) == g for r in rr])
            within.append(f"{r2q(X[k][m], y[m]):7.3f}" if m.sum() >= 5 else "      -")
        print(f"{lab:38s} {r2q(X[k], y):6.3f} {boot[k].std():6.3f}   {np.mean(d):+6.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]  {' '.join(within)}")
