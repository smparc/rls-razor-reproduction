#!/bin/bash
# Second training seed (--seed 1) of the three GSM8K runs that question 2's conclusion rests on, with the
# settings of phase3.sh. The wrong labels are the same files as seed 1 (data/*noise0.4*); the reward flips
# are redrawn, since they come from the training seed. Waits for the chemistry seed-2 queue to finish.
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/q2seed2.log
mark() { echo "##### $(date +%T) $1" >> $L; }
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" gsm8k,kl,forget >> $L; done; }
sft() { n=$1; shift; mark "$n"; [ -f runs/$n/log_history.json ] || $PY train_sft.py --out "runs/$n" --epochs 2 --save_every 1.0 --seed 1 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
grpo() { n=$1; shift; mark "$n"; [ -f runs/$n/log_history.json ] || $PY train_grpo.py --out "runs/$n" --lr 2e-6 --max_steps 100 --save_steps 50 --micro_bs 4 --seed 1 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
mark waiting
until grep -q SEED2_DONE logs/seed2.log 2>/dev/null; do sleep 60; done
mark start
grpo grpo_flip0.4_lr2e-6_s1 --reward_flip 0.4
grpo grpo_noise0.4_lr2e-6_s1 --gold_file data/gold_noise0.4.json
sft  sft_teacher7b_noise0.4_lr1e-5_s1 --data data/sft_teacher7b_noise0.4.jsonl --lr 1e-5
TASK=gsm8k CUDA_VISIBLE_DEVICES= $PY collect.py > results/summary.md 2>> $L
bash chem_s1_extra.sh
mark Q2_DONE
