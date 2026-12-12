#!/bin/bash
# Phase 1 pilots: one SFT run per data source and one short GRPO run, all fully evaluated.
cd ~/rlrazor-repro
PY=.venv/bin/python
mark() { echo "##### $(date +%T) $*"; }
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" "$2"; done; }

mark sft_human; $PY train_sft.py --data data/sft_human.jsonl --out runs/sft_human_lr1e-5 --lr 1e-5 --epochs 2 --save_every 0.5 > logs/sft_human_lr1e-5.log 2>&1
ev sft_human_lr1e-5 gsm8k,kl

mark grpo; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY train_grpo.py --out runs/grpo_lr1e-5 --lr 1e-5 --max_steps 60 --save_steps 20 --micro_bs 4 > logs/grpo_lr1e-5.log 2>&1
ev grpo_lr1e-5 gsm8k,kl

mark teacher_data; $PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct --passes 0:1,0.7:8 --out data/sft_teacher7b.jsonl > logs/data_teacher7b.log 2>&1
mark sft_teacher; $PY train_sft.py --data data/sft_teacher7b.jsonl --out runs/sft_teacher7b_lr1e-5 --lr 1e-5 --epochs 2 --save_every 0.5 > logs/sft_teacher7b_lr1e-5.log 2>&1
ev sft_teacher7b_lr1e-5 gsm8k,kl

mark forgetting; for r in sft_human_lr1e-5 grpo_lr1e-5 sft_teacher7b_lr1e-5; do ev $r forget; done

mark self_data; $PY build_sft_data.py --source model --model Qwen/Qwen2.5-0.5B-Instruct --passes 1.0:4,1.0:12 --out data/sft_self.jsonl > logs/data_self.log 2>&1
mark PILOT_DONE
