#!/bin/bash
# MNIST RL with a mean-baseline advantage (no std normalisation), on both base models.
# SFT rows are reused from the matching main sweep; teachers and students for Fig. 9 are redone.
cd ~/rlrazor-repro
export CUDA_VISIBLE_DEVICES=
PY=".venv/bin/python mnist_razor.py --workers 10"
L=logs/mnist_queue2.log
mark() { echo "##### $(date +%T) $1" >> $L; }
mark start
for v in "pt5:--pretrain_epochs 5:results_mnist_pt5" "pt60::results_mnist"; do
  IFS=: read name flags src <<< "$v"
  out=${src}_meanadv
  mkdir -p $out && cp $src/{base,ref}.pt $out/
  nice -n 10 $PY $flags --adv mean --methods grpo grpo_kl --reuse_rows $src/rows.jsonl --out $out \
    > logs/mnist_${name}_meanadv.log 2>&1
  mark "$name meanadv"
done
mark MNIST_QUEUE2_DONE
