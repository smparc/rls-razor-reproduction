"""Full-parameter SFT of Qwen2.5-0.5B-Instruct on a prompt-completion jsonl (loss on the
completion only). Saves model-only checkpoints every --save_every epochs so each run
contributes several points to the accuracy-forgetting frontier.

The GPU (Quadro RTX 6000, Turing) has no bf16, so weights stay fp32 and matmuls run in
fp16 autocast with loss scaling.

Example:
  python train_sft.py --data data/sft_human.jsonl --out runs/sft_human_lr1e-5 --lr 1e-5
"""
import argparse
import glob
import json
import math
import os

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import MODEL_ID

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="jsonl with prompt/completion columns")
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--bs", type=int, default=32, help="effective batch size (sequences)")
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--warmup", type=int, default=50)
p.add_argument("--sched", default="constant_with_warmup")
p.add_argument("--save_every", type=float, default=0.5, help="checkpoint interval in epochs")
p.add_argument("--max_length", type=int, default=1024)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--model", default=MODEL_ID, help="weights to start from (tokenizer is always the instruct one)")
p.add_argument("--mix_data", default=None, help="jsonl of general prompt/completion rows to mix in")
p.add_argument("--mix_ratio", type=float, default=0.0, help="general rows per math row")
args = p.parse_args()

ds = load_dataset("json", data_files=args.data, split="train").select_columns(["prompt", "completion"])
n_math = len(ds)
n_mix = 0
if args.mix_data and args.mix_ratio > 0:
    gen = load_dataset("json", data_files=args.mix_data, split="train").select_columns(["prompt", "completion"])
    n_mix = round(args.mix_ratio * n_math)
    assert n_mix <= len(gen), f"need {n_mix} general rows, have {len(gen)}"
    ds = concatenate_datasets([ds, gen.select(range(n_mix))]).shuffle(seed=args.seed)
steps_per_epoch = math.ceil(len(ds) / args.bs)
save_steps = max(1, round(steps_per_epoch * args.save_every))
if args.max_steps < 0:
    # End exactly on a checkpoint, so the last save isn't a near-duplicate of the previous one.
    args.max_steps = save_steps * round(args.epochs / args.save_every)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa")

cfg = SFTConfig(
    output_dir=args.out,
    learning_rate=args.lr,
    lr_scheduler_type=args.sched,
    warmup_steps=args.warmup,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.micro_bs,
    gradient_accumulation_steps=args.bs // args.micro_bs,
    weight_decay=0.0,
    max_grad_norm=1.0,
    fp16=True,
    bf16=False,
    max_length=args.max_length,
    completion_only_loss=True,
    packing=False,
    logging_steps=10,
    save_strategy="steps",
    save_steps=save_steps,
    save_only_model=True,
    report_to="none",
    seed=args.seed,
    dataloader_num_workers=2,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
trainer.train()

# Make every checkpoint directly loadable by vLLM / lm-eval.
for ck in sorted(glob.glob(os.path.join(args.out, "checkpoint-*"))):
    if not os.path.exists(os.path.join(ck, "tokenizer_config.json")):
        tok.save_pretrained(ck)
with open(os.path.join(args.out, "run_config.json"), "w") as f:
    json.dump({**vars(args), "n_examples": len(ds), "n_math": n_math, "n_mix": n_mix, "steps_per_epoch": steps_per_epoch,
               "save_steps": save_steps}, f, indent=2)
with open(os.path.join(args.out, "log_history.json"), "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)
print("DONE", args.out, flush=True)
