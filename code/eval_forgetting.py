"""The paper's six "prior task" benchmarks for one checkpoint, via lm-evaluation-harness.

Same config for every checkpoint: 0-shot, one vLLM model object reused across tasks.
- Log-likelihood tasks (HellaSwag, Winogrande, TruthfulQA-MC2, MMLU) and HumanEval
  (code completion) run without the chat template.
- IFEval runs with the chat template, since it is a chat instruction-following test.
"fast" mode uses fixed subsets of MMLU and HellaSwag (first N items) for sweeps;
"full" mode runs everything in full for final points.

Example:
  HF_ALLOW_CODE_EVAL=1 python eval_forgetting.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --out results/base/forget_seed0 --mode full
"""
import os
# Run vLLM's engine in this process so os._exit() at the end frees the GPU
# (with multiprocessing on, the engine subprocess outlives the parent).
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import os
import time

import lm_eval
from lm_eval.models.vllm_causallms import VLLM

from common import MODEL_ID

# (task, metric used in the average, limit in fast mode, apply_chat_template)
SUITE = [
    ("hellaswag", "acc_norm,none", 2000, False),
    ("winogrande", "acc,none", None, False),
    ("truthfulqa_mc2", "acc,none", None, False),
    ("mmlu", "acc,none", 40, False),  # lm-eval applies the limit per subject: 57 x 40
    ("humaneval", "pass@1,create_test", None, False),
    ("ifeval", "prompt_level_strict_acc,none", None, True),
]

p = argparse.ArgumentParser()
p.add_argument("--model", default=MODEL_ID)
p.add_argument("--out", required=True)
p.add_argument("--mode", choices=["fast", "full"], default="fast")
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--dtype", default="auto")
p.add_argument("--gpu_mem", type=float, default=0.8)
p.add_argument("--tasks", default=None, help="comma-separated subset of the suite")
p.add_argument("--smoke", type=int, default=None, help="cap every task at N items (testing only)")
args = p.parse_args()

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
os.makedirs(args.out, exist_ok=True)
wanted = set(args.tasks.split(",")) if args.tasks else None

lm = VLLM(pretrained=args.model, dtype=args.dtype, gpu_memory_utilization=args.gpu_mem,
          max_model_len=4096, seed=args.seed, batch_size="auto")

scores, timings = {}, {}
for task, metric, fast_limit, chat in SUITE:
    if wanted and task not in wanted:
        continue
    t0 = time.time()
    res = lm_eval.simple_evaluate(
        model=lm, tasks=[task], num_fewshot=0,
        limit=args.smoke if args.smoke else (fast_limit if args.mode == "fast" else None),
        apply_chat_template=chat, log_samples=True,
        confirm_run_unsafe_code=True,
        random_seed=args.seed, numpy_random_seed=args.seed, torch_random_seed=args.seed,
    )
    timings[task] = round(time.time() - t0, 1)
    all_metrics = res["results"]
    scores[task] = all_metrics[task][metric]
    with open(os.path.join(args.out, f"{task}_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    # Per-item results, for paired bootstrap confidence intervals later.
    with open(os.path.join(args.out, f"{task}_samples.jsonl"), "w") as f:
        for sub, items in res.get("samples", {}).items():
            for s in items:
                row = {"task": sub, "doc_id": s.get("doc_id")}
                row.update({k: s[k] for k in s if k.split(",")[0] in
                            {"acc", "acc_norm", "pass@1", "prompt_level_strict_acc",
                             "inst_level_strict_acc", "prompt_level_loose_acc"}})
                f.write(json.dumps(row, default=str) + "\n")
    print(f"{task}: {scores[task]:.4f}  ({timings[task]}s)", flush=True)

summary = {"model": args.model, "mode": args.mode, "seed": args.seed,
           "scores": scores, "average": sum(scores.values()) / len(scores),
           "seconds": timings}
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
# vLLM's engine process can hang on interpreter shutdown and keep holding GPU memory.
os._exit(0)
