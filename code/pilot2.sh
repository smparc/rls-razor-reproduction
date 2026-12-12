#!/bin/bash
# Phase 1 queue, reordered after GRPO at lr 1e-5 collapsed: lower-lr GRPO first.
cd ~/rlrazor-repro
PY=.venv/bin/python
mark() { echo "##### $(date +%T) $*"; }
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" "$2"; done; }

mark grpo_lr2e-6; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY train_grpo.py --out runs/grpo_lr2e-6 --lr 2e-6 --max_steps 100 --save_steps 25 --micro_bs 4 > logs/grpo_lr2e-6.log 2>&1
ev grpo_lr2e-6 gsm8k,kl

mark teacher_data; $PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct --passes 0:1,0.7:8 --out data/sft_teacher7b.jsonl > logs/data_teacher7b.log 2>&1
mark sft_teacher; $PY train_sft.py --data data/sft_teacher7b.jsonl --out runs/sft_teacher7b_lr1e-5 --lr 1e-5 --epochs 2 --save_every 0.5 > logs/sft_teacher7b_lr1e-5.log 2>&1
ev sft_teacher7b_lr1e-5 gsm8k,kl

mark kl_refresh   # re-measure KLs taken before the switch to fp16 autocast; keep the fp32 ones for comparison
for f in results/*/checkpoint-*/kl.json; do
  grep -q precision "$f" || mv "$f" "${f%kl.json}kl_fp32.json"
done
for r in sft_human_lr1e-5 grpo_lr1e-5; do ev $r kl; done

mark forgetting; for r in grpo_lr2e-6 sft_teacher7b_lr1e-5 sft_human_lr1e-5 grpo_lr1e-5; do ev $r forget; done

mark self_data; $PY build_sft_data.py --source model --model Qwen/Qwen2.5-0.5B-Instruct --passes 1.0:4,1.0:12 --out data/sft_self.jsonl > logs/data_self.log 2>&1
mark PILOT2_DONE
