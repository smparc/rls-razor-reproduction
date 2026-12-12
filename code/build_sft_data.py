"""Builds SFT datasets for the GSM8K train split, all in the same prompt format.

  human : GSM8K's own written solutions, calculator annotations removed, answer boxed.
  model : responses sampled from a model (a stronger teacher, or the base model itself),
          keeping one correct, boxed, untruncated response per question. Mirrors the
          paper's recipe (sample up to N responses, keep one that matches the answer).

Each line of the output is {"idx", "question", "answer", "prompt", "completion", ...}
with prompt/completion in TRL's conversational prompt-completion format.

Examples:
  python build_sft_data.py --source human --out data/sft_human.jsonl
  python build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct \
      --passes 0:1,0.7:8 --out data/sft_teacher7b.jsonl
  python build_sft_data.py --source model --model Qwen/Qwen2.5-0.5B-Instruct \
      --passes 1.0:8 --out data/sft_self.jsonl
"""
import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import random
import re
import time

from datasets import load_dataset

from common import build_messages, extract_pred, gold_answer, is_correct, load_task

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["human", "model"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default=None)
p.add_argument("--passes", default="0:1,0.7:8",
               help="comma list of temperature:n; each pass samples only still-unsolved questions")
p.add_argument("--max_tokens", type=int, default=1024)
p.add_argument("--gpu_mem", type=float, default=0.9)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--want", choices=["correct", "incorrect"], default="correct")
p.add_argument("--keep", type=int, default=1, help="distinct accepted samples to keep per question")
p.add_argument("--top_p", type=float, default=1.0)
p.add_argument("--split", default="train")
args = p.parse_args()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
ds = load_task(args.split)
if args.limit:
    ds = ds.select(range(args.limit))
golds = [gold_answer(a) for a in ds["answer"]]


def row(i, text, **extra):
    q = ds[i]["question"]
    return {"idx": i, "question": q, "answer": golds[i],
            "prompt": build_messages(q),
            "completion": [{"role": "assistant", "content": text}], **extra}


rows, stats = [], {"source": args.source, "task": os.environ.get("TASK", "gsm8k"), "split": args.split,
                "n_questions": len(ds)}

if args.source == "human":
    for i, ex in enumerate(ds):
        body, final = ex["answer"].split("####")
        body = re.sub(r"<<[^>]*>>", "", body).strip()
        text = f"{body}\nThe final answer is $\\boxed{{{final.strip()}}}$."
        pred, how = extract_pred(text)
        assert how == "boxed" and is_correct(pred, golds[i]), (i, text)
        rows.append(row(i, text))
else:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)
               for q in ds["question"]]
    llm = LLM(model=args.model, dtype="float16", seed=args.seed,
              gpu_memory_utilization=args.gpu_mem, max_model_len=2048)
    rng = random.Random(args.seed)
    chosen = {}                      # idx -> (text, n_tokens, pass_no)
    n_correct = [0] * len(ds)        # correct samples seen per question
    n_drawn = [0] * len(ds)
    stats["passes"] = []
    for k, spec in enumerate(args.passes.split(",")):
        temp, n = float(spec.split(":")[0]), int(spec.split(":")[1])
        todo = [i for i in range(len(ds)) if i not in chosen]
        if not todo:
            break
        sp = SamplingParams(temperature=temp, top_p=args.top_p, n=n, max_tokens=args.max_tokens,
                            seed=args.seed + k)
        t0 = time.time()
        outs = llm.generate([prompts[i] for i in todo], sp)
        n_tok = 0
        for i, out in zip(todo, outs):
            good = []
            for c in out.outputs:
                n_tok += len(c.token_ids)
                pred, how = extract_pred(c.text)
                n_drawn[i] += 1
                ok = is_correct(pred, golds[i])
                n_correct[i] += ok
                if how == "boxed" and c.finish_reason == "stop" and ok == (args.want == "correct"):
                    good.append((c.text, len(c.token_ids)))
            if good:
                # Uniformly random accepted samples, i.e. rejection sampling from the model.
                uniq = list({t: (t, nt) for t, nt in good}.values())
                chosen[i] = [(t, nt, k) for t, nt in rng.sample(uniq, min(args.keep, len(uniq)))]
        stats["passes"].append({"temperature": temp, "n": n, "questions": len(todo),
                                "solved_total": len(chosen), "gen_tokens": n_tok,
                                "seconds": round(time.time() - t0, 1)})
        print(json.dumps(stats["passes"][-1]), flush=True)
    for i in sorted(chosen):
        for text, nt, k in chosen[i]:
            rows.append(row(i, text, n_tokens=nt, pass_no=k,
                            sample_acc=n_correct[i] / max(1, n_drawn[i])))
    stats.update(model=args.model, passes_spec=args.passes)

stats["n_rows"] = len(rows)
stats["coverage"] = len({r["idx"] for r in rows}) / len(ds)
with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(args.out.replace(".jsonl", "_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2), flush=True)
os._exit(0)
