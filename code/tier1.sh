#!/bin/bash
# Follow-up batch 1 (GPU): Fig. 7 CKNNA on 5 disjoint WikiText batches, then SimPO with the loss as written
# in RL's Razor Sec. 5.1 (summed log-probs, margin 1, no scaling) at two learning rates.
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GSM_MAXTOK=1024
L=logs/tier1.log
mark() { echo "##### $(date +%T) $1" >> $L; }
mark start
# diagnostic only: how often the base model already meets the margin, under each loss
# (sum loss: 95.5% of pairs already past the margin, so LRs are taken from the paper's 1e-5..9e-5 range)
[ -f runs/_simpo_margin_sum/margin_check.json ] || $PY train_simpo.py --data data/simpo_pairs.jsonl \
  --out runs/_simpo_margin_sum --loss sum --beta 1 --gamma 1 --margin_check 1000 > logs/simpo_margin.log 2>&1
mark cka_batches
for ck in $(cat data/cka_batch_ckpts.txt); do
  out=results/$(basename $(dirname $ck))/$(basename $ck)/cka_batches.json
  [ -f $out ] || $PY cka.py --model $ck --out $out --batches 5 >> logs/cka_batches.log 2>&1
done
for lr in 1e-5 3e-5; do
  n=simpo_sum_lr$lr
  mark $n
  $PY train_simpo.py --data data/simpo_pairs.jsonl --out runs/$n --loss sum --beta 1 --gamma 1 --lr $lr \
    --epochs 2 --save_every 0.5 > logs/$n.log 2>&1
  for ck in $(ls -d runs/$n/checkpoint-* | sort -V); do
    ./eval_ckpt.sh "$ck" "results/$n/$(basename $ck)" gsm8k,kl,forget,klgen,cka,klref >> $L
  done
done
$PY collect.py > results/summary.md 2>> $L && $PY paper_figs.py >> $L 2>&1
mark TIER1_DONE
