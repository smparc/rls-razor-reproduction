#!/bin/bash
# Main sweep, batch A: SFT runs that actually move GSM8K (higher LRs), SFT on the model's own
# correct answers (offline rejection-sampling fine-tuning, for Q1), and a longer GRPO run.
cd ~/rlrazor-repro
PY=.venv/bin/python
mark() { echo "##### $(date +%T) $*"; }
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" gsm8k,kl,forget; done; }
sft() { mark "$1"; $PY train_sft.py --data "data/$2.jsonl" --out "runs/$1" --lr "$3" --epochs 2 --save_every 0.5 > "logs/$1.log" 2>&1; ev "$1"; }

rm -rf runs/sft_teacher7b_lr1e-5/checkpoint-458 results/sft_teacher7b_lr1e-5/checkpoint-458   # near-duplicate of 456

sft sft_teacher7b_lr3e-5 sft_teacher7b 3e-5
sft sft_self_lr1e-5 sft_self 1e-5
mark grpo_lr3e-6; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY train_grpo.py --out runs/grpo_lr3e-6 --lr 3e-6 --max_steps 200 --save_steps 50 --micro_bs 4 > logs/grpo_lr3e-6.log 2>&1
ev grpo_lr3e-6
sft sft_teacher7b_lr1e-4 sft_teacher7b 1e-4
sft sft_self_lr3e-5 sft_self 3e-5
$PY collect.py > results/summary.md && $PY plot.py
mark PHASE2A_DONE
