#!/bin/bash
# Diagnostics, run after phase3: (1) does self-SFT lose GSM8K only under greedy decoding?
# (2) does it memorise the train questions? (3) does SFT improve GSM8K with a decaying LR?
cd ~/rlrazor-repro
PY=.venv/bin/python
L=logs/phase3b.log
mark() { echo "##### $(date +%T) $1" >> $L; }
until grep -q PHASE3_DONE logs/phase3.log; do sleep 120; done
mark start
D=results_diag
for m in base:Qwen/Qwen2.5-0.5B-Instruct self1e-5:runs/sft_self_lr1e-5/checkpoint-408 \
         self3e-5:runs/sft_self_lr3e-5/checkpoint-408 teacher1e-5:runs/sft_teacher7b_lr1e-5/checkpoint-456 \
         grpo2e-6:runs/grpo_lr2e-6/checkpoint-100; do
  n=${m%%:*}; ck=${m#*:}
  $PY eval_gsm8k.py --model "$ck" --out $D/$n/test_t1 --temperature 1.0 --n_samples 4 --dtype float16 > logs/diag_${n}_t1.log 2>&1
  $PY eval_gsm8k.py --model "$ck" --out $D/$n/train_greedy --split train --limit 1000 --dtype float16 > logs/diag_${n}_train.log 2>&1
  mark "diag $n"
done
mark sft_teacher7b_cos_lr2e-5
$PY train_sft.py --out runs/sft_teacher7b_cos_lr2e-5 --data data/sft_teacher7b.jsonl --lr 2e-5 --sched cosine \
  --epochs 2 --save_every 1.0 > logs/sft_teacher7b_cos_lr2e-5.log 2>&1
for ck in $(ls -d runs/sft_teacher7b_cos_lr2e-5/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/sft_teacher7b_cos_lr2e-5/$(basename $ck)" gsm8k,kl,forget,klgen >> $L
done
$PY collect.py > results/summary.md && $PY plot.py >> $L 2>&1
mark PHASE3B_DONE
