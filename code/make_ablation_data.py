"""Builds two datasets from already-sampled answers.

  data/simpo_pairs.jsonl   chosen = teacher SFT answer, rejected = an incorrect answer from an
                           external model (Qwen2.5-1.5B-Instruct), same question (Sec. 5.1 SimPO)
  data/sft_self_flip{p}.jsonl  SFT on the model's own answers where a fraction p of the training
                           rows are the model's own *incorrect* answers: the SFT counterpart of
                           flipping GRPO rewards (a flipped correctness filter)

Example:
  python make_ablation_data.py --p 0.4
"""
import argparse
import json
import random

p = argparse.ArgumentParser()
p.add_argument("--p", type=float, default=0.4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dir", default="data", help="data/chem for the chem task (pairs only)")
args = p.parse_args()


def load(path):
    return {r["idx"]: r for r in map(json.loads, open(path))}


teacher, neg_ext = load(f"{args.dir}/sft_teacher7b.jsonl"), load(f"{args.dir}/neg_ext.jsonl")
n = 0
with open(f"{args.dir}/simpo_pairs.jsonl", "w") as f:
    for i in sorted(set(teacher) & set(neg_ext)):
        f.write(json.dumps({"idx": i, "prompt": teacher[i]["prompt"],
                            "chosen": teacher[i]["completion"][0]["content"],
                            "rejected": neg_ext[i]["completion"][0]["content"]}) + "\n")
        n += 1
print(f"simpo pairs: {n} (teacher rows {len(teacher)}, external negatives {len(neg_ext)})")
if args.dir != "data":
    raise SystemExit

self_rows, neg_self = load("data/sft_self.jsonl"), load("data/neg_self.jsonl")
rng = random.Random(args.seed)
cand = sorted(set(self_rows) & set(neg_self))
k = round(args.p * len(self_rows))
assert k <= len(cand), (k, len(cand))
flip = set(rng.sample(cand, k))
tag = f"{args.p:g}"
with open(f"data/sft_self_flip{tag}.jsonl", "w") as f:
    for i in sorted(self_rows):
        r = neg_self[i] if i in flip else self_rows[i]
        f.write(json.dumps({**r, "flipped": i in flip}) + "\n")
print(f"self flip p={args.p}: {k} of {len(self_rows)} rows replaced by the model's own wrong answers")
