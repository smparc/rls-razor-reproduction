"""Summarises a GRPO training log in blocks of steps: python grpo_log.py logs/grpo_x.log [block]"""
import ast
import re
import sys

block = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rows = [ast.literal_eval(m) for m in re.findall(r"\{'loss'[^}]*\}", open(sys.argv[1]).read())]
rows = [d for d in rows if "reward" in d]
keys = {"reward": "reward", "entropy": "entropy", "len": "completions/mean_length",
        "clip": "completions/clipped_ratio", "zero_std": "frac_reward_zero_std", "s/step": "step_time"}
print("steps     " + "  ".join(f"{k:>8}" for k in keys))
for i in range(0, len(rows), block):
    ch = rows[i:i + block]
    vals = [sum(float(d.get(v, "nan")) for d in ch) / len(ch) for v in keys.values()]
    print(f"{i+1:>3}-{i+len(ch):<4}  " + "  ".join(f"{x:8.3f}" for x in vals))
