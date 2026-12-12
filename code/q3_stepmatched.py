"""Question 3 at equal optimizer steps, from existing checkpoints: general-data mixes vs SFT with no mix, at the
same number of steps (batch size is the same), with paired item-level bootstrap CIs as in fig2_paired.py."""
import json, os
import numpy as np
METRIC = {"hellaswag": "acc_norm", "winogrande": "acc", "truthfulqa_mc2": "acc",
          "mmlu": "acc", "humaneval": "pass@1", "ifeval": "prompt_level_strict_acc"}
def load(d):
    f = {}
    for t, m in METRIC.items():
        rows = sorted((json.loads(l) for l in open(f"{d}/forget/{t}_samples.jsonl")), key=lambda r: (r["task"], r["doc_id"]))
        f[t] = np.array([float(r[m]) for r in rows])
    g = np.array([json.loads(l)["acc"] for l in open(f"{d}/gsm8k/records.jsonl")], dtype=float)
    return f, g
PAIRS = [("sft_teacher7b_mixself0.5_lr1e-5/checkpoint-344", "sft_teacher7b_lr1e-5/checkpoint-342"),
         ("sft_teacher7b_mixself1_lr1e-5/checkpoint-458", "sft_teacher7b_lr1e-5/checkpoint-456"),
         ("sft_teacher7b_mixorig1_lr1e-5/checkpoint-458", "sft_teacher7b_lr1e-5/checkpoint-456"),
         ("sft_teacher7b_mixself2_lr1e-5/checkpoint-687", "sft_teacher7b_mixself0.5_lr1e-5/checkpoint-688")]
M = {n: load(f"results/{n}") for pr in PAIRS for n in pr}
rng = np.random.default_rng(0)
sizes = {t: len(next(iter(M.values()))[0][t]) for t in METRIC}
ng = len(next(iter(M.values()))[1])
B = 2000
res = {pr: ([], []) for pr in PAIRS}
for _ in range(B):
    fi = {t: rng.integers(0, sizes[t], sizes[t]) for t in METRIC}
    gi = rng.integers(0, ng, ng)
    for a, b in PAIRS:
        fa, ga = M[a]; fb, gb = M[b]
        res[(a, b)][0].append(np.mean([fa[t][fi[t]].mean() - fb[t][fi[t]].mean() for t in METRIC]))
        res[(a, b)][1].append(ga[gi].mean() - gb[gi].mean())
out = []
for a, b in PAIRS:
    fa, ga = M[a]; fb, gb = M[b]
    dp = 100 * np.mean([fa[t].mean() - fb[t].mean() for t in METRIC]); dg = 100 * (ga.mean() - gb.mean())
    pl, ph = np.percentile(res[(a, b)][0], [2.5, 97.5]) * 100; gl, gh = np.percentile(res[(a, b)][1], [2.5, 97.5]) * 100
    print(f"{a:48s} vs {b:46s} gsm {100*ga.mean():.1f} vs {100*gb.mean():.1f}  d_gsm {dg:+.2f} [{gl:+.2f},{gh:+.2f}]  d_prior {dp:+.2f} [{pl:+.2f},{ph:+.2f}]")
    out.append({"A": a, "B": b, "d_prior": dp, "d_prior_ci": [pl, ph], "d_gsm": dg, "d_gsm_ci": [gl, gh]})
json.dump(out, open("results/q3_stepmatched.json", "w"), indent=1)
