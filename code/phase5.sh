#!/bin/bash
# Phase 5: close the remaining gaps to the paper's protocol (data scale, sweep, seeds, KL estimators).
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/phase5.log
mark() { echo "##### $(date +%T) $1" >> $L; }
ALL=gsm8k,kl,forget,klgen,klref,cka
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" $ALL >> $L; done; }
sft() { n=$1; shift; mark "$n"; $PY train_sft.py --out "runs/$n" "$@" > "logs/$n.log" 2>&1; ev "$n"; }
grpo() { n=$1; shift; mark "$n"; $PY train_grpo.py --out "runs/$n" --max_steps 100 --micro_bs 4 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
until grep -q PHASE4_DONE logs/phase4.log 2>/dev/null; do sleep 60; done
mark start
$PY build_kl_ref.py >> $L 2>&1
# Ordered by value, so cutting the tail later loses the least.
# 1) KL on reference solutions for every existing checkpoint (cheap, tests the paper's KL law another way).
mark "klref existing"
for ck in $(ls -d runs/*/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/$(basename $(dirname $ck))/$(basename $ck)" klgen,klref,cka >> $L
done
# 2) The paper's SFT data scale.
# The paper's SFT set has ~57k examples; ours has 7.3k. Keep up to 4 distinct correct teacher answers per question.
$PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct --passes 0.7:4,0.7:8 --keep 4 \
  --out data/sft_teacher7b_x4.jsonl > logs/build_teacher7b_x4.log 2>&1
python3 -c "import json;d=json.load(open('data/sft_teacher7b_x4_stats.json'));print('teacher x4', d['n_rows'], d['coverage'])" >> $L
sft sft_teacher7bx4_lr1e-5 --data data/sft_teacher7b_x4.jsonl --lr 1e-5 --epochs 2 --save_every 0.5
sft sft_teacher7bx4_cos_lr2e-5 --data data/sft_teacher7b_x4.jsonl --lr 2e-5 --sched cosine --epochs 2 --save_every 0.5
# 3) More of the paper's SFT sweep (Table 2: batch size {16..128}, epochs {1,2}, schedule {constant, cosine}).
sft sft_teacher7b_bs128_cos_lr3e-5 --data data/sft_teacher7b.jsonl --lr 3e-5 --bs 128 --micro_bs 8 --sched cosine \
  --warmup 10 --epochs 2 --save_every 0.5
sft sft_teacher7b_bs16_lr1e-5 --data data/sft_teacher7b.jsonl --lr 1e-5 --bs 16 --micro_bs 8 --epochs 1 --save_every 0.5
# 4) Third seeds of the key pair.
grpo grpo_lr2e-6_s2 --lr 2e-6 --save_steps 50 --seed 2
sft sft_teacher7b_lr1e-5_s2 --data data/sft_teacher7b.jsonl --lr 1e-5 --epochs 2 --save_every 1.0 --seed 2
for ck in $(ls -d runs/*/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/$(basename $(dirname $ck))/$(basename $ck)" klgen,klref,cka >> $L
done
CUDA_VISIBLE_DEVICES= $PY weight_stats.py runs/*/checkpoint-* >> logs/weight_stats.log 2>&1
$PY collect.py > results/summary.md && $PY plot.py >> $L 2>&1 && $PY paper_figs.py >> $L 2>&1
mark PHASE5_DONE
