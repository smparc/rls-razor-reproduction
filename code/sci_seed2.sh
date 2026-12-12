#!/bin/bash
# Second training seed (--seed 1) of the chemistry runs behind most Fig. 2 / Fig. 7 pairs. Same settings as
# sci.sh. Runs go to runs_chem_s1/, results to results_chem_s1/ under the same run names, so the analysis
# scripts run unchanged with RESULTS_DIR / RUNS_DIR pointed there (seed2_analysis.sh).
cd ~/rlrazor-repro
PY=.venv/bin/python
export TASK=chem PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GSM_MAXTOK=1024
L=logs/seed2.log
R=results_chem_s1
EV=gsm8k,kl,forget,cka
mkdir -p runs_chem_s1 $R; [ -e $R/base ] || ln -s ../results_chem/base $R/base
mark() { echo "##### $(date +%T) $1" >> $L; }
evalrun() {
  for ck in $(ls -d runs_chem_s1/$1/checkpoint-* | sort -V); do
    ./eval_ckpt.sh "$ck" "$R/$1/$(basename $ck)" $EV >> $L
    o=$R/$1/$(basename $ck)/cka_batches.json
    [ -f $o ] || $PY cka.py --model $ck --out $o --batches 5 >> logs/cka_batches.log 2>&1
  done
}
grpo() { n=$1; shift; mark $n
  [ -f runs_chem_s1/$n/log_history.json ] || $PY train_grpo.py --out runs_chem_s1/$n --micro_bs 4 --save_steps 25 --seed 1 "$@" > logs/chem_s1_$n.log 2>&1
  evalrun $n; }
sft() { n=$1; shift; mark $n
  [ -f runs_chem_s1/$n/log_history.json ] || $PY train_sft.py --data data/chem/sft_teacher7b.jsonl --out runs_chem_s1/$n \
    --bs 16 --warmup 10 --epochs 2 --save_every 0.5 --seed 1 "$@" > logs/chem_s1_$n.log 2>&1
  evalrun $n; }
mark start
grpo grpo_lr2e-6 --lr 2e-6 --max_steps 150
sft  sft_teacher7b_lr1e-5 --lr 1e-5
sft  sft_teacher7b_lr1e-4 --lr 1e-4
# SFT lr 3e-5 runs later, from q2_seed2.sh via chem_s1_extra.sh (order amended before any result; see PREREGISTERED.md)
mark TRAIN_DONE
[ -f seed2_analysis.sh ] && bash seed2_analysis.sh >> $L 2>&1
mark SEED2_DONE
