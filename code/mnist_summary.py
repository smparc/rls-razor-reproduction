"""One-screen summary of MNIST result folders: Table 1 R^2, trade-off frontiers, Fig. 9 matches.

Example:
  python mnist_summary.py results_mnist results_mnist_pt5
"""
import json
import os
import sys

for d in sys.argv[1:]:
    print("==", d)
    t = json.load(open(f"{d}/table1.json"))
    print("  R2: " + "  ".join("%s=%.3f" % (k, v["r2"]) for k, v in sorted(t.items(), key=lambda kv: -kv[1]["r2"])))
    rows = [json.loads(l) for l in open(f"{d}/rows.jsonl")]
    ms = ("grpo", "grpo_kl", "oracle", "sft1", "sft2")
    def fr(m, x):
        c = [r["prior_acc"] for r in rows if r["method"] == m and r["new_acc"] >= x]
        return max(c) * 100 if c else float("nan")
    print("  best prior-task accuracy at new-task accuracy >= x:")
    print("    x     " + "  ".join("%7s" % m for m in ms))
    for x in (0.90, 0.92, 0.94, 0.96, 0.97):
        print("    %.2f  " % x + "  ".join("%7.1f" % fr(m, x) for m in ms))
    if os.path.exists(f"{d}/fig9_match.json"):
        for k, v in json.load(open(f"{d}/fig9_match.json")).items():
            print("  fig9 %-8s teacher %.3f/%.3f kl %.2f | student %.3f/%.3f kl %.2f | dNew %+.1f SE dPrior %+.1f SE" % (
                k, v["teacher"]["new_acc"], v["teacher"]["prior_acc"], v["teacher"]["kl_fwd"],
                v["nearest_student"]["new_acc"], v["nearest_student"]["prior_acc"], v["nearest_student"]["kl_fwd"],
                v["delta_new_se"], v["delta_prior_se"]))
