#!/bin/bash
# CPU-only MNIST follow-ups, run one after another after the paper-matched sweep.
cd ~/rlrazor-repro
PY=".venv/bin/python mnist_razor.py --workers 10"
export CUDA_VISIBLE_DEVICES=
L=logs/mnist_queue.log
mark() { echo "##### $(date +%T) $1" >> $L; }
until grep -q "^DONE" logs/mnist_pt5.log 2>/dev/null; do sleep 30; done
mark start
# 1) Fig. 9 with several RL teachers along the frontier, for both base models.
nice -n 10 $PY --pretrain_epochs 5 --out results_mnist_pt5 --stage distill > logs/mnist_pt5_distill.log 2>&1; mark "pt5 distill"
nice -n 10 $PY --out results_mnist --stage distill > logs/mnist_distill.log 2>&1; mark "pt60 distill"
# 2) SFT labels drawn afresh each step instead of once per image (both base models).
mkdir -p results_mnist_pt5_resample results_mnist_resample
cp results_mnist_pt5/{base,ref}.pt results_mnist_pt5_resample/
cp results_mnist/{base,ref}.pt results_mnist_resample/
nice -n 10 $PY --pretrain_epochs 5 --resample_labels --out results_mnist_pt5_resample > logs/mnist_pt5_resample.log 2>&1; mark "pt5 resample"
nice -n 10 $PY --resample_labels --out results_mnist_resample > logs/mnist_resample.log 2>&1; mark "pt60 resample"
mark MNIST_QUEUE_DONE
