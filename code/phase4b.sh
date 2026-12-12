#!/bin/bash
# After Phase 4: forward KL along the GSM8K reference solutions (exact over the vocabulary at each
# position), for every checkpoint. A second, pre-specified estimator for the paper's Fig. 11 law.
cd ~/rlrazor-repro
L=logs/phase4b.log
mark() { echo "##### $(date +%T) $1" >> $L; }
until grep -q PHASE4_DONE logs/phase4.log 2>/dev/null; do sleep 60; done
mark start
[ -f data/kl_samples_ref.jsonl ] || .venv/bin/python build_kl_ref.py >> $L 2>&1
for ck in $(ls -d runs/*/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/$(basename $(dirname $ck))/$(basename $ck)" klref >> $L
done
.venv/bin/python collect.py > results/summary.md 2>> $L && .venv/bin/python paper_figs.py >> $L 2>&1
mark PHASE4B_DONE
