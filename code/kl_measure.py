"""KL between the base model pi0 and a fine-tuned checkpoint pi on the new task.

Forward KL (the paper's forgetting predictor):  E_{x~GSM8K, y~pi0}[ sum_t KL(pi0(.|x,y<t) || pi(.|x,y<t)) ]
Each per-token term is computed exactly over the full vocabulary, which is unbiased for
the sequence-level KL and has much lower variance than a log-ratio Monte Carlo estimate.
Responses y ~ pi0 (T=1) are sampled once and cached, so every checkpoint is scored on
identical sequences.

With --reverse, also E_{y~pi}[ sum_t KL(pi(.|x,y<t) || pi0(.|x,y<t)) ] on fresh samples from pi.

Example:
  python kl_measure.py --model runs/sft_human/checkpoint-234 --out results/sft_human/ck234/kl.json
"""
import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID, build_messages, load_task

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--base", default=MODEL_ID)
p.add_argument("--samples", default="data/kl_samples_base.jsonl", help="cache of y ~ pi0")
p.add_argument("--n_prompts", type=int, default=512)
p.add_argument("--max_tokens", type=int, default=512)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--fp32", action="store_true", help="full fp32 forward (slow on Turing); default is fp16 autocast")
p.add_argument("--reverse", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--prompts", default="gsm8k", help="'gsm8k' (test questions) or a jsonl with a 'prompt' messages column")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.base)


def sample(model_path, gpu_mem):
    """One T=1 response per prompt for the first n_prompts prompts."""
    from vllm import LLM, SamplingParams
    if args.prompts == "gsm8k":
        msgs = [build_messages(q) for q in
                load_task("test").select(range(min(args.n_prompts, len(load_task("test")))))["question"]]
    else:
        msgs = [json.loads(l)["prompt"] for l in open(args.prompts)][:args.n_prompts]
    prompt_ids = [tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True) for m in msgs]
    prompt_ids = [list(x["input_ids"]) if isinstance(x, dict) or hasattr(x, "keys") else list(x)
                  for x in prompt_ids]
    llm = LLM(model=model_path, tokenizer=args.base, dtype="float16", seed=args.seed,
              gpu_memory_utilization=gpu_mem, max_model_len=1024)
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    outs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sp)
    rows = [{"i": i, "prompt_ids": ids, "completion_ids": list(o.outputs[0].token_ids)}
            for i, (ids, o) in enumerate(zip(prompt_ids, outs))]
    del llm
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def seq_kl(p_model, q_model, rows):
    """Per-sequence sum over completion tokens of KL(p || q), exact over the vocabulary."""
    per_seq, per_tok = [], []
    for b in range(0, len(rows), args.batch):
        chunk = rows[b:b + args.batch]
        seqs = [r["prompt_ids"] + r["completion_ids"] for r in chunk]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)   # positions that predict a completion token
        for j, (s, r) in enumerate(zip(seqs, chunk)):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
            lp = len(r["prompt_ids"])
            mask[j, lp - 1:len(s) - 1] = True
        ids, att, mask = ids.cuda(), att.cuda(), mask.cuda()
        # Matmuls in fp16 (weights stay fp32); softmax and KL in fp32.
        with torch.autocast("cuda", dtype=torch.float16, enabled=not args.fp32):
            logits_p = p_model(input_ids=ids, attention_mask=att).logits
            logits_q = q_model(input_ids=ids, attention_mask=att).logits
        lp_p = F.log_softmax(logits_p.float(), -1)
        del logits_p
        lp_q = F.log_softmax(logits_q.float(), -1)
        del logits_q
        kl = (lp_p.exp() * (lp_p - lp_q)).sum(-1)              # [B, L]
        kl = (kl * mask).sum(-1)
        per_seq += kl.tolist()
        per_tok += (kl / mask.sum(-1).clamp(min=1)).tolist()
        del lp_p, lp_q
    n = len(per_seq)
    mean = sum(per_seq) / n
    se = (sum((x - mean) ** 2 for x in per_seq) / (n - 1) / n) ** 0.5
    return {"seq_kl": mean, "seq_kl_se": se, "tok_kl": sum(per_tok) / n, "n": n}


t0 = time.time()
if os.path.exists(args.samples):
    base_rows = [json.loads(l) for l in open(args.samples)]
else:
    base_rows = sample(args.base, 0.5)
    os.makedirs(os.path.dirname(args.samples) or ".", exist_ok=True)
    with open(args.samples, "w") as f:
        for r in base_rows:
            f.write(json.dumps(r) + "\n")
pol_rows = sample(args.model, 0.25) if args.reverse else None

load = dict(dtype=torch.float32, attn_implementation="sdpa")
base = AutoModelForCausalLM.from_pretrained(args.base, **load).cuda().eval()
pol = AutoModelForCausalLM.from_pretrained(args.model, **load).cuda().eval()

res = {"model": args.model, "base": args.base, "n_prompts": args.n_prompts,
       "precision": "fp32" if args.fp32 else "fp16-autocast",
       "forward": seq_kl(base, pol, base_rows)}       # KL(pi0 || pi), y ~ pi0
if pol_rows is not None:
    res["reverse"] = seq_kl(pol, base, pol_rows)      # KL(pi || pi0), y ~ pi
    res["policy_mean_len"] = sum(len(r["completion_ids"]) for r in pol_rows) / len(pol_rows)
res["base_mean_len"] = sum(len(r["completion_ids"]) for r in base_rows) / len(base_rows)
res["seconds"] = round(time.time() - t0, 1)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2), flush=True)
os._exit(0)
