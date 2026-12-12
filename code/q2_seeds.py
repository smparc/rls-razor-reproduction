"""Question 2 across two training seeds: each noisy run vs the clean run of the same seed and vs the base model,
with paired item-level bootstrap CIs (as in fig2_paired.py). Seed 2 runs carry the suffix _s1."""
import json, os
import numpy as np
METRIC = {"hellaswag": "acc_norm", "winogrande": "acc", "truthfulqa_mc2": "acc",
          "mmlu": "acc", "humaneval": "pass@1", "ifeval": "prompt_level_strict_acc"}
def load(fdir, gdir):
    f = {}
    for t, m in METRIC.items():
        rows = sorted((json.loads(l) for l in open(f"{fdir}/{t}_samples.jsonl")), key=lambda r: (r["task"], r["doc_id"]))
        f[t] = np.array([float(r[m]) for r in rows])
    return f, np.array([json.loads(l)["acc"] for l in open(f"{gdir}/records.jsonl")], dtype=float)
ck = lambda n: load(f"results/{n}/forget", f"results/{n}/gsm8k")
M = {"base": load("results/base/forget_fast_seed0", "results/base/gsm8k_greedy_seed0")}
ROWS = []  # (label, noisy, clean)
for sfx, seed in (("", 1), ("_s1", 2)):
    clean_g = f"grpo_lr2e-6{sfx}/checkpoint-100"
    clean_s = "sft_teacher7b_lr1e-5/checkpoint-456" if seed == 1 else "sft_teacher7b_lr1e-5_s1/checkpoint-458"
    ROWS += [(f"seed {seed}  GRPO clean", clean_g, None),
             (f"seed {seed}  GRPO 40% rewards flipped", f"grpo_flip0.4_lr2e-6{sfx}/checkpoint-100", clean_g),
             (f"seed {seed}  GRPO 40% wrong gold", f"grpo_noise0.4_lr2e-6{sfx}/checkpoint-100", clean_g),
             (f"seed {seed}  SFT clean", clean_s, None),
             (f"seed {seed}  SFT 40% wrong labels", f"sft_teacher7b_noise0.4_lr1e-5{sfx}/checkpoint-458", clean_s)]
ROWS = [r for r in ROWS if os.path.exists(f"results/{r[1]}/forget/summary.json")]
for _, a, b in ROWS:
    for n in (a, b):
        if n and n not in M:
            M[n] = ck(n)
rng = np.random.default_rng(0)
sizes = {t: len(M["base"][0][t]) for t in METRIC}; ng = len(M["base"][1])
prs = sorted({(a, "base") for _, a, _ in ROWS} | {(a, b) for _, a, b in ROWS if b})
bs = {pr: ([], []) for pr in prs}
for _ in range(2000):
    fi = {t: rng.integers(0, sizes[t], sizes[t]) for t in METRIC}; gi = rng.integers(0, ng, ng)
    for a, b in prs:
        fa, ga = M[a]; fb, gb = M[b]
        bs[(a, b)][0].append(np.mean([fa[t][fi[t]].mean() - fb[t][fi[t]].mean() for t in METRIC]))
        bs[(a, b)][1].append(ga[gi].mean() - gb[gi].mean())
def d(a, b):
    fa, ga = M[a]; fb, gb = M[b]
    dp = 100 * np.mean([fa[t].mean() - fb[t].mean() for t in METRIC]); dg = 100 * (ga.mean() - gb.mean())
    pl, ph = np.percentile(bs[(a, b)][0], [2.5, 97.5]) * 100; gl, gh = np.percentile(bs[(a, b)][1], [2.5, 97.5]) * 100
    return dg, (gl, gh), dp, (pl, ph)
out = []
print(f"{'run':34s} {'GSM8K':>6s}  {'dGSM vs base':>22s}  {'dprior vs base':>22s}  {'dGSM vs clean':>22s}  {'dprior vs clean':>22s}")
for lab, a, b in ROWS:
    acc = 100 * M[a][1].mean()
    g0, gc0, p0, pc0 = d(a, "base")
    row = {"label": lab, "run": a, "gsm8k": acc, "d_gsm_base": g0, "d_gsm_base_ci": gc0, "d_prior_base": p0, "d_prior_base_ci": pc0}
    s = f"{lab:34s} {acc:6.1f}  {g0:+6.2f} [{gc0[0]:+6.2f},{gc0[1]:+6.2f}]  {p0:+6.2f} [{pc0[0]:+6.2f},{pc0[1]:+6.2f}]"
    if b:
        g1, gc1, p1, pc1 = d(a, b)
        row.update({"vs": b, "d_gsm_clean": g1, "d_gsm_clean_ci": gc1, "d_prior_clean": p1, "d_prior_clean_ci": pc1})
        s += f"  {g1:+6.2f} [{gc1[0]:+6.2f},{gc1[1]:+6.2f}]  {p1:+6.2f} [{pc1[0]:+6.2f},{pc1[1]:+6.2f}]"
    print(s); out.append(row)
json.dump(out, open("results/q2_seeds.json", "w"), indent=1)
