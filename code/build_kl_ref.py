"""Teacher-forced sequences for a second forward-KL estimator: the GSM8K test questions with
their reference (human) solutions as y, instead of samples from pi0. The paper does not say
which responses its KL was measured on, so we report both.

Example:
  python build_kl_ref.py   # writes data/kl_samples_ref.jsonl
"""
import argparse
import json
import re

from datasets import load_dataset
from transformers import AutoTokenizer

from common import MODEL_ID, build_messages

p = argparse.ArgumentParser()
p.add_argument("--from_rows", default=None,
               help="SFT-format jsonl of correct reference answers on the test split (used for tasks "
                    "without written solutions, e.g. chem: teacher answers)")
p.add_argument("--out", default="data/kl_samples_ref.jsonl")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL_ID)
ids = lambda x: list(x["input_ids"]) if hasattr(x, "keys") else list(x)
if args.from_rows:
    with open(args.out, "w") as f:
        for r in map(json.loads, open(args.from_rows)):
            p_ = ids(tok.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True))
            full = ids(tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True))
            assert full[:len(p_)] == p_
            f.write(json.dumps({"i": r["idx"], "prompt_ids": p_, "completion_ids": full[len(p_):]}) + "\n")
    print("wrote", args.out)
    raise SystemExit
with open("data/kl_samples_ref.jsonl", "w") as f:
    for i, ex in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        body, final = ex["answer"].split("####")
        text = re.sub(r"<<[^>]*>>", "", body).strip() + f"\nThe final answer is $\\boxed{{{final.strip()}}}$."
        msgs = build_messages(ex["question"])
        p = ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        full = ids(tok.apply_chat_template(msgs + [{"role": "assistant", "content": text}], tokenize=True))
        f.write(json.dumps({"i": i, "prompt_ids": p, "completion_ids": full[len(p):]}) + "\n")
print("wrote data/kl_samples_ref.jsonl")
