#!/bin/bash
# After the queue: redo the one chem KL measurement that hit a vLLM CUDA-graph error, then re-collect.
cd ~/rlrazor-repro
while ! grep -q "EXTRA_DONE" logs/sci.log 2>/dev/null; do sleep 60; done
rm -f results_chem/grpo_lr2e-6/checkpoint-25/kl.log
TASK=chem ./eval_ckpt.sh runs_chem/grpo_lr2e-6/checkpoint-25 results_chem/grpo_lr2e-6/checkpoint-25 kl >> logs/sci.log
TASK=chem .venv/bin/python collect.py > results_chem/summary.md 2>> logs/sci.log
echo "##### $(date +%T) FIXKL_DONE" >> logs/sci.log
