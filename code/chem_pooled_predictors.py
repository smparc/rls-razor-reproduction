"""Forgetting predictors pooled over both chemistry seeds (GRPO + SFT checkpoints, quadratic R^2), from results_chem_both/ as built by seed2_analysis.sh."""
import csv, re, numpy as np
rows=[r for r in csv.DictReader(open("results_chem_both/summary.csv")) if r["run"]!="base"]
def num(v):
    try: return float(v)
    except: return np.nan
def grp(run):
    r=run.split("/")[0]
    if re.search(r"noise|flip|mix",r): return "study"
    return "GRPO" if r.startswith("grpo") else "R01" if r.startswith("reinforce01") else "SimPO" if r.startswith("simpo") else "SFT"
def r2q(x,y):
    c=np.polyfit(x,y,2); return 1-((y-np.polyval(c,x))**2).sum()/((y-y.mean())**2).sum()
rng=np.random.default_rng(0)
for k,lab in [("fwd_tok_kl","fwd KL/token"),("fwd_kl","fwd KL/response"),("rev_kl","rev KL/response"),("cknna","CKNNA"),("gen_kl","fwd KL general chat")]:
    rr=[r for r in rows if grp(r["run"]) in ("GRPO","SFT") and not np.isnan(num(r[k]))]
    x=np.array([num(r[k]) for r in rr]); y=np.array([num(r["prior_avg"]) for r in rr])
    s2=sum(r["run"].split("/")[0].endswith("_s1") for r in rr)
    bs=[r2q(x[i],y[i]) for i in (rng.integers(0,len(x),len(x)) for _ in range(1000))]
    w={g:r2q(np.array([num(r[k]) for r in rr if grp(r["run"])==g]),np.array([num(r["prior_avg"]) for r in rr if grp(r["run"])==g])) for g in ("GRPO","SFT")}
    print(f"{lab:22s} n={len(rr)} (seed2 {s2})  R2 {r2q(x,y):.3f}  SE {np.std(bs):.3f}  GRPO {w['GRPO']:.3f}  SFT {w['SFT']:.3f}")
