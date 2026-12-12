"""Gathers every evaluated checkpoint into results/summary.csv.

Per checkpoint: GSM8K greedy accuracy, the six prior-task scores and their average,
forward/reverse KL to the base model, and paired-bootstrap 95% CIs for the change versus
the base model (items resampled within each benchmark, same items for both models).
"""
import csv
import glob
import json
import os
import re

import numpy as np

# TASK=chem reads results_chem/ (accuracy in <ckpt>/chem/) and writes results_chem/summary.csv.
# The accuracy column keeps the name "gsm8k" so the figure scripts work for either task.
TASK = os.environ.get("TASK", "gsm8k")
R = "results" if TASK == "gsm8k" else f"results_{TASK}"
R = os.environ.get("RESULTS_DIR", R)          # e.g. results_chem_s1 for the second training seed
ACC = "gsm8k" if TASK == "gsm8k" else TASK
RUNS = "runs" if TASK == "gsm8k" else f"runs_{TASK}"
RUNS = os.environ.get("RUNS_DIR", RUNS)

METRIC = {"hellaswag": "acc_norm", "winogrande": "acc", "truthfulqa_mc2": "acc",
          "mmlu": "acc", "humaneval": "pass@1", "ifeval": "prompt_level_strict_acc"}
B = 2000
rng = np.random.default_rng(0)


def forget_items(d):
    """{task: (keys, values)} with items in a fixed order, or None if not evaluated."""
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    out = {}
    for task, m in METRIC.items():
        rows = [json.loads(l) for l in open(os.path.join(d, f"{task}_samples.jsonl"))]
        rows.sort(key=lambda r: (r["task"], r["doc_id"]))
        out[task] = ([(r["task"], r["doc_id"]) for r in rows],
                     np.array([float(r[m]) for r in rows]))
    return out


def gsm_items(d):
    f = os.path.join(d, "records.jsonl")
    if not os.path.exists(f):
        return None
    return np.array([json.loads(l)["acc"] for l in open(f)])


def boot_ci(diff_fn, sizes):
    """95% percentile CI of diff_fn(list of index arrays) under item resampling."""
    stats = [diff_fn([rng.integers(0, n, n) for n in sizes]) for _ in range(B)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


base_f = forget_items("results/base/forget_fast_seed0")
base_g = gsm_items("results/base/gsm8k_greedy_seed0" if TASK == "gsm8k" else f"{R}/base/{ACC}")
tasks = list(METRIC)


def row_for(name, f_items, g_items, kl, meta):
    r = {"run": name, **meta}
    if g_items is not None:
        r["gsm8k"] = g_items.mean()
        d = g_items - base_g
        lo, hi = boot_ci(lambda ix: d[ix[0]].mean(), [len(d)])
        r.update(gsm8k_delta=d.mean(), gsm8k_lo=lo, gsm8k_hi=hi)
    if f_items is not None:
        for t in tasks:
            assert f_items[t][0] == base_f[t][0], f"item mismatch in {t} for {name}"
            r[t] = f_items[t][1].mean()
        r["prior_avg"] = np.mean([r[t] for t in tasks])
        r["prior_avg_no_he"] = np.mean([r[t] for t in tasks if t != "humaneval"])
        diffs = [f_items[t][1] - base_f[t][1] for t in tasks]
        r["prior_delta"] = np.mean([d.mean() for d in diffs])
        lo, hi = boot_ci(lambda ix: np.mean([d[i].mean() for d, i in zip(diffs, ix)]),
                         [len(d) for d in diffs])
        r.update(prior_lo=lo, prior_hi=hi)
    if kl:
        r["fwd_kl"] = kl["forward"]["seq_kl"]
        r["fwd_kl_se"] = kl["forward"]["seq_kl_se"]
        r["fwd_tok_kl"] = kl["forward"]["tok_kl"]
        if "reverse" in kl:
            r["rev_kl"] = kl["reverse"]["seq_kl"]
            r["policy_len"] = kl.get("policy_mean_len")
    return r


rows = [row_for("base", base_f, base_g, {"forward": {"seq_kl": 0, "seq_kl_se": 0, "tok_kl": 0}},
                {"method": "base", "step": 0})]
for run_dir in sorted(glob.glob(f"{R}/*/")):
    run = os.path.basename(run_dir.rstrip("/"))
    if run == "base":
        continue
    cfg_f = f"{RUNS}/{run}/run_config.json"
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    method = next((m for m in ("grpo", "reinforce01", "simpo") if run.startswith(m)), "sft")
    for ck in sorted(glob.glob(f"{run_dir}checkpoint-*"), key=lambda s: int(s.rsplit("-", 1)[1])):
        step = int(ck.rsplit("-", 1)[1])
        meta = {"method": method, "step": step, "lr": cfg.get("lr"),
                "data": os.path.basename(cfg.get("data", "")) or None}
        if method == "sft" and cfg.get("steps_per_epoch"):
            meta["epoch"] = round(step / cfg["steps_per_epoch"], 2)
        klf = os.path.join(ck, "kl.json")
        rows.append(row_for(f"{run}/{os.path.basename(ck)}", forget_items(os.path.join(ck, "forget")),
                            gsm_items(os.path.join(ck, ACC)),
                            json.load(open(klf)) if os.path.exists(klf) else None, meta))
        for fn, keys in (("cka.json", ("cka", "cknna")), ("weights.json", ("l1", "l2", "frac_unchanged"))):
            # (cka_batches.json, five WikiText batches, is read by the figure scripts)
            fp = os.path.join(ck, fn)
            if os.path.exists(fp):
                d = json.load(open(fp))
                rows[-1].update({("w_" + k if fn == "weights.json" else k): d[k] for k in keys})
        klr = os.path.join(ck, "kl_ref.json")
        if os.path.exists(klr):
            g = json.load(open(klr))["forward"]
            rows[-1]["ref_kl"], rows[-1]["ref_tok_kl"] = g["seq_kl"], g["tok_kl"]
        klg = os.path.join(ck, "kl_general.json")
        if os.path.exists(klg):
            g = json.load(open(klg))["forward"]
            rows[-1]["gen_kl"], rows[-1]["gen_kl_se"] = g["seq_kl"], g["seq_kl_se"]

cols = ["run", "method", "data", "lr", "step", "epoch", "gsm8k", "gsm8k_lo", "gsm8k_hi",
        "prior_avg", "prior_delta", "prior_lo", "prior_hi", "prior_avg_no_he", *tasks,
        "fwd_kl", "fwd_kl_se", "fwd_tok_kl", "rev_kl", "policy_len", "gen_kl", "gen_kl_se", "ref_kl", "ref_tok_kl", "cka", "cknna", "w_l1", "w_l2", "w_frac_unchanged"]
with open(f"{R}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)


def fmt(v, p=3):
    return "" if v is None else (f"{v:.{p}f}" if isinstance(v, (float, np.floating)) else str(v))


print("| run | GSM8K | Δ vs base [95% CI] | prior avg | Δ prior [95% CI] | fwd KL | rev KL |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    g = fmt(r.get("gsm8k"))
    gd = (f"{r['gsm8k_delta']*100:+.1f} [{r['gsm8k_lo']*100:+.1f}, {r['gsm8k_hi']*100:+.1f}]"
          if "gsm8k_delta" in r and r["run"] != "base" else "")
    pa = fmt(r.get("prior_avg"))
    pd = (f"{r['prior_delta']*100:+.2f} [{r['prior_lo']*100:+.2f}, {r['prior_hi']*100:+.2f}]"
          if "prior_delta" in r and r["run"] != "base" else "")
    print(f"| {r['run']} | {g} | {gd} | {pa} | {pd} | {fmt(r.get('fwd_kl'), 2)} | {fmt(r.get('rev_kl'), 2)} |")
