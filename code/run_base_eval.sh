#!/usr/bin/env bash
# Phase 0: reference numbers for the base model, and run-to-run noise of the eval stack.
# Run on the GPU box inside tmux:  tmux new -d -s base 'bash run_base_eval.sh > logs/base_eval.log 2>&1'
set -u
cd ~/rlrazor-repro
. .venv/bin/activate
M=Qwen/Qwen2.5-0.5B-Instruct
OUT=results/base
mkdir -p "$OUT" logs
export HF_ALLOW_CODE_EVAL=1

step() { echo; echo "##### $(date -u +%H:%M:%S) $*"; }

for s in 0 1 2; do
  step "gsm8k greedy seed $s"
  python eval_gsm8k.py --model $M --out $OUT/gsm8k_greedy_seed$s --seed $s --dtype float16
done

# Sampled accuracy at the GRPO rollout temperature (4 samples per question).
step "gsm8k T=1.0 x4"
python eval_gsm8k.py --model $M --out $OUT/gsm8k_t1_n4 --seed 0 --temperature 1.0 --n_samples 4 --dtype float16

for s in 0 1 2; do
  step "forgetting fast seed $s"
  python eval_forgetting.py --model $M --out $OUT/forget_fast_seed$s --mode fast --seed $s --dtype float16
done

step "forgetting full seed 0"
python eval_forgetting.py --model $M --out $OUT/forget_full_seed0 --mode full --seed 0 --dtype float16

step ALL_DONE
