#!/bin/bash
# MNIST follow-ups (CPU). The paper does not give the RL group size; we used 8. Dose-response over
# group size on both paper-matched bases (SFT rows reused), then two more pretraining seeds at group 8.
cd ~/rlrazor-repro
export CUDA_VISIBLE_DEVICES=
PY=".venv/bin/python mnist_razor.py --workers 10"
L=logs/mnist_queue3.log
mark() { echo "##### $(date +%T) $1" >> $L; }
mark start
for G in 32 16; do
  for v in "s0:--pretrain_epochs 5:results_mnist_pt5" "s1:--pretrain_epochs 5 --pretrain_seed 1:results_mnist_pt5_seed1"; do
    IFS=: read name flags src <<< "$v"
    out=${src}_g$G
    mkdir -p $out && cp $src/base.pt $src/ref.pt $out/
    nice -n 10 $PY $flags --group $G --methods grpo grpo_kl --reuse_rows $src/rows.jsonl --out $out \
      > logs/mnist_${name}_g$G.log 2>&1
    mark "$name g$G"
  done
done
for s in 2 3; do
  nice -n 10 $PY --pretrain_epochs 5 --pretrain_seed $s --out results_mnist_pt5_seed$s > logs/mnist_pt5_seed$s.log 2>&1
  mark "seed$s"
done
mark MNIST_QUEUE3_DONE
