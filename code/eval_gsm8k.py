"""GSM8K accuracy for one checkpoint, with per-question records for paired bootstrap.

Example:
  python eval_gsm8k.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/base/gsm8k_seed0
"""
import os
# Run vLLM's engine in this process so os._exit() at the end frees the GPU
# (with multiprocessing on, the engine subprocess outlives the parent).
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import os
import time

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import MODEL_ID, build_messages, extract_pred, gold_answer, is_correct, load_task

p = argparse.ArgumentParser()
p.add_argument("--model", default=MODEL_ID)
p.add_argument("--out", required=True, help="output directory")
p.add_argument("--split", default="test")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--n_samples", type=int, default=1)
p.add_argument("--max_tokens", type=int, default=1024)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--dtype", default="auto")
p.add_argument("--gpu_mem", type=float, default=0.85)
p.add_argument("--tokenizer", default=None, help="chat template source (default: the model)")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
ds = load_task(args.split)
if args.limit:
    ds = ds.select(range(args.limit))

tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
prompts = [
    tok.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)
    for q in ds["question"]
]

llm = LLM(model=args.model, tokenizer=args.tokenizer or args.model, seed=args.seed, dtype=args.dtype,
          gpu_memory_utilization=args.gpu_mem, max_model_len=max(2048, args.max_tokens + 512))
sp = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens,
                    n=args.n_samples, seed=args.seed,
                    stop_token_ids=[151645, 151643])  # <|im_end|>, <|endoftext|>
t0 = time.time()
outputs = llm.generate(prompts, sp)
gen_s = time.time() - t0

records, n_correct, n_strict, n_trunc, n_tokens, n_total = [], 0, 0, 0, 0, 0
for i, (ex, out) in enumerate(zip(ds, outputs)):
    gold = gold_answer(ex["answer"])
    samples = []
    for c in out.outputs:
        pred, how = extract_pred(c.text)
        ok = is_correct(pred, gold)
        n_correct += ok
        n_strict += ok and how == "boxed"
        n_trunc += c.finish_reason == "length"
        n_tokens += len(c.token_ids)
        n_total += 1
        samples.append({"text": c.text, "pred": pred, "how": how, "correct": ok,
                        "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
    records.append({"idx": i, "gold": gold, "acc": sum(s["correct"] for s in samples) / len(samples),
                    "samples": samples})

summary = {
    "model": args.model, "task": os.environ.get("TASK", "gsm8k"), "split": args.split, "seed": args.seed,
    "temperature": args.temperature, "n_samples": args.n_samples, "n_questions": len(ds),
    "accuracy": n_correct / n_total,            # boxed answer, falling back to last number
    "accuracy_strict_boxed": n_strict / n_total,  # only counts answers inside \boxed{}
    "truncated_frac": n_trunc / n_total,
    "mean_tokens": n_tokens / n_total,
    "generation_seconds": round(gen_s, 1),
}
with open(os.path.join(args.out, "records.jsonl"), "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
# vLLM's engine process can hang on interpreter shutdown and keep holding GPU memory.
os._exit(0)
