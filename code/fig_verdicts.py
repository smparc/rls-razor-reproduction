"""Applies the criteria fixed in results_chem_s1/PREREGISTERED.md to the second-seed analysis outputs."""
import json, os
import numpy as np

def cknna(R, run):
    f = f"{R}/{run}/cka_batches.json"
    if not os.path.exists(f):
        return None
    d = json.load(open(f)); b = d.get("batches", d) if isinstance(d, dict) else d
    return np.array([x["cknna"] for x in b])

F2 = "Fig2: SFT ckpt vs nearest-accuracy GRPO (GRPO - SFT)"
F2_ONCE = "Fig2: SFT ckpt vs nearest-accuracy GRPO (GRPO - SFT, each checkpoint once)"
out = {}
for R, tag in [("results_chem_s1", "seed2"), ("results_chem", "seed1")]:
    mp = json.load(open(f"{R}/matched_pairs.json"))
    pairs = mp[F2]["pairs"]
    sig_rl = sum(p["d_prior_ci"][0] > 0 for p in pairs)
    sig_sft = sum(p["d_prior_ci"][1] < 0 for p in pairs)
    once = mp.get(F2_ONCE, {})
    gaps, allpos = [], True
    for p in pairs:
        a, b = cknna(R, p["A"]), cknna(R, p["B"])
        if a is None or b is None:
            allpos = None; continue
        d = a - b; gaps.append(float(d.mean())); allpos = allpos and bool((d > 0).all()) if allpos is not None else None
    out[tag] = {"n_pairs": len(pairs), "sig_rl": sig_rl, "sig_sft": sig_sft,
                "pooled": mp[F2]["pooled_d_prior"], "pooled_ci": mp[F2]["pooled_ci"],
                "once_n": len(once.get("pairs", [])), "once_pooled": once.get("pooled_d_prior"), "once_ci": once.get("pooled_ci"),
                "cknna_gaps": [round(g, 3) for g in gaps], "cknna_all_batches_positive": allpos,
                "cknna_max_gap": round(max(gaps), 3) if gaps else None,
                "pairs": [(p["A"], p["B"], round(p["gsm_A"] * 100, 1), round(p["gsm_B"] * 100, 1), round(p["d_prior"], 2),
                           [round(v, 2) for v in p["d_prior_ci"]]) for p in pairs]}
s2, s1 = out["seed2"], out["seed1"]
if s2["n_pairs"] < 2:
    fig2 = "not testable on seed 2 (fewer than two pairs)"
elif s2["sig_sft"] == 0 and s2["once_ci"] and s2["once_ci"][0] > 0:
    fig2 = "replicates"
else:
    fig2 = "does not replicate"
direction = s2["cknna_all_batches_positive"] is True and all(g > 0 for g in s2["cknna_gaps"]) and len(s2["cknna_gaps"]) > 0
size = direction and (s2["cknna_max_gap"] or 0) >= 0.19 and (s1["cknna_max_gap"] or 0) >= 0.19
fig7 = "Strong" if size else ("Partial (direction replicates, size criterion not met)" if direction else "Partial (direction does not replicate)")
pf = json.load(open("results_chem_s1/analysis/paper_figs_both.json")) if os.path.exists("results_chem_s1/analysis/paper_figs_both.json") else None
fig11 = None
if pf:
    f = pf["fig11_r2"]; r2 = f["fwd_tok_kl"]; v, xm = f["fwd_tok_kl_vertex"], f["fwd_tok_kl_xmax"]
    mono = not (0 < v < xm)
    fig11 = {"r2_token": round(r2, 3), "r2_response": round(f["fwd_kl"], 3), "vertex": round(v, 3), "xmax": round(xm, 3),
             "n": f["fwd_tok_kl_n"], "monotone": mono,
             "verdict": "Strong" if (r2 >= 0.65 and mono) else ("Partial" if r2 >= 0.30 else "Not reproduced")}
print(json.dumps({"fig2_chem": fig2, "fig7": fig7, "fig11": fig11, **out}, indent=1))
