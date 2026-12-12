"""General (non-math) chat data to mix into SFT, from UltraChat-200k first-turn prompts.

Two kinds of responses for the same prompt pool:
  data/general_self.jsonl  the base model's own response (T=1, i.e. a sample from pi0):
                           "replay" data that pulls the model back to its own behaviour
  data/general_orig.jsonl  UltraChat's original response (written by another model)
Also writes data/general_kl_prompts.jsonl: 512 held-out prompts for measuring KL off-task.

Example:
  python build_general_data.py --n 24000
"""
import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import random

from datasets import load_dataset
from transformers import AutoTokenizer

from common import MODEL_ID

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=24000, help="prompts to read from the stream")
p.add_argument("--max_prompt", type=int, default=256, help="max templated prompt tokens")
p.add_argument("--max_tokens", type=int, default=768, help="max response tokens")
p.add_argument("--n_kl", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL_ID)
stream = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
pool = []
for ex in stream:
    if len(pool) >= args.n:
        break
    msgs = ex["messages"]
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        continue
    prompt = [{"role": "user", "content": msgs[0]["content"]}]
    ids = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    if len(ids) > args.max_prompt:
        continue
    pool.append({"prompt": prompt, "prompt_ids": list(ids), "orig": msgs[1]["content"], "id": ex["prompt_id"]})
random.Random(args.seed).shuffle(pool)
kl_pool, pool = pool[:args.n_kl], pool[args.n_kl:]
print(f"{len(pool)} training prompts, {len(kl_pool)} held out for KL", flush=True)

with open("data/general_kl_prompts.jsonl", "w") as f:
    for r in kl_pool:
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n")

# Original responses that fit in the SFT context window.
n_orig = 0
with open("data/general_orig.jsonl", "w") as f:
    for r in pool:
        n_resp = len(tok(r["orig"])["input_ids"])
        if len(r["prompt_ids"]) + n_resp + 2 <= 1024:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"],
                                "completion": [{"role": "assistant", "content": r["orig"]}]}) + "\n")
            n_orig += 1

# The base model's own responses (T=1), kept only if they finished.
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL_ID, dtype="float16", seed=args.seed, gpu_memory_utilization=0.9, max_model_len=1024)
sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
outs = llm.generate([{"prompt_token_ids": r["prompt_ids"]} for r in pool], sp)
n_self = n_trunc = 0
lens = []
with open("data/general_self.jsonl", "w") as f:
    for r, o in zip(pool, outs):
        c = o.outputs[0]
        if c.finish_reason != "stop":
            n_trunc += 1
            continue
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"],
                            "completion": [{"role": "assistant", "content": c.text}],
                            "n_tokens": len(c.token_ids)}) + "\n")
        n_self += 1
        lens.append(len(c.token_ids))
stats = {"pool": len(pool), "orig_rows": n_orig, "self_rows": n_self, "self_truncated": n_trunc,
         "self_mean_tokens": sum(lens) / max(1, len(lens)), "kl_prompts": len(kl_pool)}
json.dump(stats, open("data/general_stats.json", "w"), indent=2)
print(json.dumps(stats), flush=True)
os._exit(0)
