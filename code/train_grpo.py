"""GRPO (Dr. GRPO variant, as in the paper) on GSM8K train with a binary correctness
reward. No KL penalty, no std normalisation of rewards, constant length normalisation.
vLLM runs colocated on the same GPU for rollouts.

Example:
  python train_grpo.py --out runs/grpo_lr1e-5 --lr 1e-5 --max_steps 50
"""
import argparse
import glob
import json
import os
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import MODEL_ID, build_messages, extract_pred, gold_answer, is_correct, load_task

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--prompts", type=int, default=32, help="prompts per optimizer step")
p.add_argument("--group", type=int, default=8, help="samples per prompt")
p.add_argument("--micro_bs", type=int, default=16, help="completions per forward/backward")
p.add_argument("--mu", type=int, default=1, help="optimizer passes per generation batch")
p.add_argument("--max_completion", type=int, default=512)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--save_steps", type=int, default=25)
p.add_argument("--vllm_mem", type=float, default=0.3)
p.add_argument("--grad_ckpt", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--gold_file", default=None, help="json list of gold answers by train index (label noise)")
p.add_argument("--adv", choices=["grpo", "reinforce01"], default="grpo",
               help="reinforce01: advantage = 1 for correct, 0 for incorrect (the paper's 1-0 Reinforce)")
p.add_argument("--reward_flip", type=float, default=0.0, help="flip each reward with this probability")
args = p.parse_args()

ds = load_task("train")
train_gold = json.load(open(args.gold_file)) if args.gold_file else None
ds = ds.map(lambda ex, i: {"prompt": build_messages(ex["question"]),
                           "clean_gold": gold_answer(ex["answer"]),
                           "gold": train_gold[i] if train_gold else gold_answer(ex["answer"])},
            with_indices=True, remove_columns=ds.column_names)
flip_rng = random.Random(args.seed + 12345)


def _correct(completions, gold):
    out = []
    for c, g in zip(completions, gold):
        text = c[0]["content"] if isinstance(c, list) else c
        pred, _how = extract_pred(text)
        out.append(1.0 if is_correct(pred, g) else 0.0)
    return out


LAST_REWARDS = []


def correctness_reward(completions, gold, **_):
    """The training reward: correctness against the (possibly noisy) gold, possibly flipped."""
    rewards = _correct(completions, gold)
    if args.reward_flip > 0:
        rewards = [1.0 - r if flip_rng.random() < args.reward_flip else r for r in rewards]
    LAST_REWARDS[:] = rewards
    return rewards


class Reinforce01Trainer(GRPOTrainer):
    """GRPO machinery (vLLM rollouts, Dr. GRPO token-sum loss) with A(x, y) = R(y) in {0, 1}."""

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        adv = out["advantages"]
        r = torch.tensor(LAST_REWARDS, dtype=adv.dtype, device=adv.device)
        assert r.numel() == adv.numel(), (r.numel(), adv.numel())   # single process: no slicing
        out["advantages"] = r
        return out


def clean_accuracy(completions, clean_gold, **_):
    """Logged only (weight 0): correctness against the true answer."""
    return _correct(completions, clean_gold)


tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="sdpa")
completions_per_step = args.prompts * args.group

cfg = GRPOConfig(
    output_dir=args.out,
    learning_rate=args.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=args.warmup,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.micro_bs,
    gradient_accumulation_steps=completions_per_step // args.micro_bs,
    num_generations=args.group,
    max_completion_length=args.max_completion,
    temperature=args.temperature,
    top_p=1.0,
    beta=0.0,
    loss_type="dr_grpo",
    scale_rewards="none",
    num_iterations=args.mu,
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=args.vllm_mem,
    vllm_max_model_length=1024,
    gradient_checkpointing=bool(args.grad_ckpt),
    weight_decay=0.0,
    max_grad_norm=1.0,
    fp16=True,
    bf16=False,
    logging_steps=1,
    save_strategy="steps",
    save_steps=args.save_steps,
    save_only_model=True,
    report_to="none",
    seed=args.seed,
    reward_weights=[1.0, 0.0],
)
Trainer = Reinforce01Trainer if args.adv == "reinforce01" else GRPOTrainer
trainer = Trainer(model=model, reward_funcs=[correctness_reward, clean_accuracy], args=cfg,
                      train_dataset=ds, processing_class=tok)
trainer.train()

for ck in sorted(glob.glob(os.path.join(args.out, "checkpoint-*"))):
    if not os.path.exists(os.path.join(ck, "tokenizer_config.json")):
        tok.save_pretrained(ck)
with open(os.path.join(args.out, "run_config.json"), "w") as f:
    json.dump({**vars(args), "task": os.environ.get("TASK", "gsm8k")}, f, indent=2)
with open(os.path.join(args.out, "log_history.json"), "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)
print("DONE", args.out, flush=True)
os._exit(0)
