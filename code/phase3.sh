#!/bin/bash
# Phase 3: label/reward noise (Q2) and general-data mixing (Q3), then KL on general prompts.
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/phase3.log
mark() { echo "##### $(date +%T) $1" >> $L; }
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" gsm8k,kl,forget >> $L; done; }
sft() { n=$1; shift; mark "$n"; $PY train_sft.py --out "runs/$n" --epochs 2 --save_every 1.0 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
grpo() { n=$1; shift; mark "$n"; $PY train_grpo.py --out "runs/$n" --lr 2e-6 --max_steps 100 --save_steps 50 --micro_bs 4 "$@" > "logs/$n.log" 2>&1; ev "$n"; }

mark data
$PY make_noise.py --p 0.2 >> $L 2>&1
$PY make_noise.py --p 0.4 >> $L 2>&1
$PY build_general_data.py > logs/build_general.log 2>&1
tail -1 logs/build_general.log >> $L
# smoke tests of the new options (2 steps each, thrown away)
$PY train_grpo.py --out runs/_smoke_grpo --lr 2e-6 --max_steps 2 --save_steps 100 --micro_bs 4 \
  --gold_file data/gold_noise0.4.json --reward_flip 0.2 > logs/_smoke_grpo.log 2>&1 && mark "smoke grpo ok" || mark "SMOKE GRPO FAILED"
$PY train_sft.py --out runs/_smoke_sft --data data/sft_teacher7b_noise0.2.jsonl --mix_data data/general_self.jsonl \
  --mix_ratio 2 --max_steps 2 --save_every 100 > logs/_smoke_sft.log 2>&1 && mark "smoke sft ok" || mark "SMOKE SFT FAILED"
rm -rf runs/_smoke_grpo runs/_smoke_sft

# Q2: same wrong labels for both methods (p of gold answers shuffled), plus GRPO reward flips
sft sft_teacher7b_noise0.2_lr1e-5 --data data/sft_teacher7b_noise0.2.jsonl --lr 1e-5
sft sft_teacher7b_noise0.4_lr1e-5 --data data/sft_teacher7b_noise0.4.jsonl --lr 1e-5
grpo grpo_noise0.4_lr2e-6 --gold_file data/gold_noise0.4.json
grpo grpo_flip0.2_lr2e-6 --reward_flip 0.2
grpo grpo_flip0.4_lr2e-6 --reward_flip 0.4
# Q3: general data mixed into teacher SFT (general rows per math row)
for r in 0.25 0.5 1 2; do
  sft sft_teacher7b_mixself${r}_lr1e-5 --data data/sft_teacher7b.jsonl --lr 1e-5 --mix_data data/general_self.jsonl --mix_ratio $r
done
sft sft_teacher7b_mixorig1_lr1e-5 --data data/sft_teacher7b.jsonl --lr 1e-5 --mix_data data/general_orig.jsonl --mix_ratio 1
# Off-task KL for every checkpoint
mark klgen
for ck in $(ls -d runs/*/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/$(basename $(dirname $ck))/$(basename $ck)" klgen >> $L
done
$PY collect.py > results/summary.md && $PY plot.py >> $L 2>&1
mark PHASE3_DONE
