#!/bin/bash
# Fast end-to-end check of every Phase 1 script.
cd ~/rlrazor-repro
PY=.venv/bin/python
set -x
$PY build_sft_data.py --source human --out data/sft_human.jsonl 2>&1 | tail -8
$PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct --passes 0:1,0.7:4 --limit 32 --out smoke/teacher.jsonl 2>&1 | grep -E '^\{|"coverage"|Error|error' | tail -8
$PY kl_measure.py --model Qwen/Qwen2.5-0.5B-Instruct --n_prompts 16 --samples smoke/kl_samples.jsonl --reverse --out smoke/kl_self.json 2>&1 | grep -E 'seq_kl|tok_kl|Error|error' | tail -8
$PY train_sft.py --data data/sft_human.jsonl --out smoke/sft --max_steps 4 --warmup 1 2>&1 | grep -E "'loss'|loss|Error|error|DONE" | tail -8
nvidia-smi --query-gpu=memory.used --format=csv
$PY train_grpo.py --out smoke/grpo --max_steps 2 --prompts 8 --save_steps 2 --warmup 1 2>&1 | grep -E "reward|step_time|Error|error|DONE|memory|Traceback" | tail -20
ls smoke/grpo/checkpoint-2 2>&1
echo SMOKE_DONE
