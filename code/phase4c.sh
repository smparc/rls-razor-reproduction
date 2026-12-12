#!/bin/bash
# After Phase 4b: SimPO at a lower learning rate. At lr 1e-6 and 1e-5 SimPO drove the loss to ~0 within
# one epoch and the policy degenerated (likelihood displacement: chosen and rejected are near-identical
# samples, so pushing the rejected one down pushes shared tokens down too); GSM8K fell to 28% -> 0%.
# 3e-7 is inside the SimPO paper's range (3e-7 - 1e-6). Checkpoints every half epoch trace the curve.
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GSM_MAXTOK=1024
L=logs/phase4c.log
mark() { echo "##### $(date +%T) $1" >> $L; }
until grep -q PHASE4B_DONE logs/phase4b.log 2>/dev/null; do sleep 60; done
mark simpo_lr3e-7
$PY train_simpo.py --data data/simpo_pairs.jsonl --out runs/simpo_lr3e-7 --lr 3e-7 --epochs 2 --save_every 0.5 \
  > logs/simpo_lr3e-7.log 2>&1
for ck in $(ls -d runs/simpo_lr3e-7/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/simpo_lr3e-7/$(basename $ck)" gsm8k,kl,forget,klgen,cka,klref >> $L
done
$PY collect.py > results/summary.md 2>> $L && $PY paper_figs.py >> $L 2>&1
mark PHASE4C_DONE
