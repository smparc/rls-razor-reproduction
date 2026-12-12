"""Label noise shared by SFT and GRPO, so both methods see the same wrong labels.

A random fraction p of GSM8K train questions get a wrong gold answer: the gold answers of
the chosen questions are shuffled among themselves (no question keeps its own value), so
wrong answers look like real GSM8K answers.

Writes:
  data/gold_noise{p}.json            list of 7473 gold answers by train index (GRPO --gold_file)
  data/sft_teacher7b_noise{p}.jsonl  teacher SFT data; for the chosen questions the number in
                                     the final \\boxed{} is replaced by the wrong gold answer

Example:
  python make_noise.py --p 0.2
"""
import argparse
import json
import random

from datasets import load_dataset

from common import gold_answer, last_boxed

p = argparse.ArgumentParser()
p.add_argument("--p", type=float, required=True)
p.add_argument("--sft", default="data/sft_teacher7b.jsonl")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

golds = [gold_answer(a) for a in load_dataset("openai/gsm8k", "main", split="train")["answer"]]
rng = random.Random(args.seed)
chosen = sorted(rng.sample(range(len(golds)), round(args.p * len(golds))))

# Shuffle answers among the chosen questions until none keeps its own value.
vals = [golds[i] for i in chosen]
for _ in range(100):
    perm = vals[:]
    rng.shuffle(perm)
    bad = [k for k in range(len(perm)) if perm[k] == vals[k]]
    for k in bad:                      # fix stragglers by swapping with a random partner
        for _ in range(100):
            m = rng.randrange(len(perm))
            if perm[m] != vals[k] and perm[k] != vals[m]:
                perm[k], perm[m] = perm[m], perm[k]
                break
    if all(a != b for a, b in zip(perm, vals)):
        break
noisy = golds[:]
for i, v in zip(chosen, perm):
    noisy[i] = v
assert sum(a != b for a, b in zip(noisy, golds)) == len(chosen)

tag = f"{args.p:g}"
with open(f"data/gold_noise{tag}.json", "w") as f:
    json.dump(noisy, f)


def fmt(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


n_rows = n_noisy = 0
with open(args.sft) as fin, open(f"data/sft_teacher7b_noise{tag}.jsonl", "w") as fout:
    for line in fin:
        row = json.loads(line)
        n_rows += 1
        i = row["idx"]
        if noisy[i] != golds[i]:
            msg = row["completion"][0]
            text = msg["content"]
            start = text.rfind("\\boxed")
            inner = last_boxed(text)
            assert inner is not None, i
            brace = text.find("{", start)
            msg["content"] = text[:brace + 1] + fmt(noisy[i]) + text[brace + 1 + len(inner):]
            row["noisy_answer"] = noisy[i]
            n_noisy += 1
        fout.write(json.dumps(row) + "\n")
print(f"p={args.p}: {len(chosen)} wrong gold answers; SFT rows {n_rows}, noisy {n_noisy} "
      f"({n_noisy / n_rows:.1%})")
