#!/bin/bash
# Third SFT run of the second chemistry seed (lr 3e-5), moved after the question-2 runs; then the seed-2
# analysis is rerun with it included.
cd ~/rlrazor-repro
PY=.venv/bin/python
export TASK=chem PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GSM_MAXTOK=1024
L=logs/seed2.log
R=results_chem_s1
EV=gsm8k,kl,forget,cka
mark() { echo "##### $(date +%T) $1" >> $L; }
n=sft_teacher7b_lr3e-5; mark $n
[ -f runs_chem_s1/$n/log_history.json ] || $PY train_sft.py --data data/chem/sft_teacher7b.jsonl --out runs_chem_s1/$n \
  --bs 16 --warmup 10 --epochs 2 --save_every 0.5 --seed 1 --lr 3e-5 > logs/chem_s1_$n.log 2>&1
for ck in $(ls -d runs_chem_s1/$n/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "$R/$n/$(basename $ck)" $EV >> $L
  o=$R/$n/$(basename $ck)/cka_batches.json
  [ -f $o ] || $PY cka.py --model $ck --out $o --batches 5 >> logs/cka_batches.log 2>&1
done
bash seed2_analysis.sh >> $L 2>&1
mark EXTRA_DONE
