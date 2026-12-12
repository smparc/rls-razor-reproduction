#!/bin/bash
# Analysis of the second chemistry training seed, run by sci_seed2.sh after training. Two views:
#   results_chem_s1/    seed 2 alone: pairs formed within the seed (the replication test)
#   results_chem_both/  both seeds pooled (seed-2 runs named *_s1), built as symlinks
# Text outputs go to results_chem_s1/analysis/.
cd ~/rlrazor-repro
export TASK=chem CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
O=results_chem_s1/analysis; mkdir -p $O
RESULTS_DIR=results_chem_s1 RUNS_DIR=runs_chem_s1 $PY collect.py > results_chem_s1/summary.md 2> $O/collect_s1.err
RESULTS_DIR=results_chem_s1 $PY fig2_paired.py > $O/matched_pairs_s1.txt 2>&1
RESULTS_DIR=results_chem_s1 $PY cknna_pairs.py > $O/cknna_pairs_s1.txt 2>&1
RESULTS_DIR=results_chem_s1 $PY paper_figs.py > $O/paper_figs_s1.json 2> $O/paper_figs_s1.err
# pooled view
rm -rf results_chem_both runs_chem_both; mkdir -p results_chem_both runs_chem_both
ln -s ../results_chem/base results_chem_both/base
for d in results_chem/*/; do n=$(basename $d); ls -d $d/checkpoint-* >/dev/null 2>&1 && ln -s ../results_chem/$n results_chem_both/$n && ln -s ../runs_chem/$n runs_chem_both/$n; done
for d in results_chem_s1/*/; do n=$(basename $d); ls -d $d/checkpoint-* >/dev/null 2>&1 && ln -s ../results_chem_s1/$n results_chem_both/${n}_s1 && ln -s ../runs_chem_s1/$n runs_chem_both/${n}_s1; done
RESULTS_DIR=results_chem_both RUNS_DIR=runs_chem_both $PY collect.py > results_chem_both/summary.md 2> $O/collect_both.err
RESULTS_DIR=results_chem_both $PY fig2_paired.py > $O/matched_pairs_both.txt 2>&1
RESULTS_DIR=results_chem_both $PY cknna_pairs.py > $O/cknna_pairs_both.txt 2>&1
RESULTS_DIR=results_chem_both $PY table1_llm_sens.py > $O/table1_both.txt 2>&1
RESULTS_DIR=results_chem_both $PY paper_figs.py > $O/paper_figs_both.json 2> $O/paper_figs_both.err
$PY fig_verdicts.py > $O/verdicts.json 2> $O/verdicts.err
echo "seed2 analysis done $(date +%T)"
