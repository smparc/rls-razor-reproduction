"""Five-batch CKNNA gaps (RL - SFT) for the Fig. 2 and Fig. 4 matched pairs of a results folder."""
import json, os, numpy as np
R = os.environ.get("RESULTS_DIR", "results_chem")
mp=json.load(open(f"{R}/matched_pairs.json"))
def batches(run):
    f=f"{R}/{run}/cka_batches.json"
    if not os.path.exists(f): return None
    d=json.load(open(f)); b=d.get("batches", d) if isinstance(d,dict) else d
    return np.array([x["cknna"] for x in b])
for sec in ["Fig2: SFT ckpt vs nearest-accuracy GRPO (GRPO - SFT)","Fig4: 1-0 REINFORCE vs nearest-accuracy SFT (R01 - SFT)"]:
    print("==",sec)
    ds=[]
    for p in mp[sec]["pairs"]:
        a,b=(p["A"],p["B"]) if isinstance(p,dict) and "A" in p else (p[0],p[1])
        xa,xb=batches(a),batches(b)
        if xa is None or xb is None: print(a,b,"missing"); continue
        d=xa-xb; ds.append(d)
        print("%-36s %-38s %.3f %.3f  diff %+.3f [%+.3f,%+.3f]"%(a,b,xa.mean(),xb.mean(),d.mean(),d.min(),d.max()))
    if ds: print("pooled mean diff %+.3f"%np.mean([d.mean() for d in ds]))
