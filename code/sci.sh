#!/bin/bash
# Science Q&A: SciKnowEval Chemistry L3 four-option questions, the paper's task for Fig. 4 and one of
# its Fig. 2 panels. Same methods, prompts-style, evaluations and analysis as GSM8K; runs go to
# runs_chem/, results to results_chem/. Starts when the GPU batch before it is done.
cd ~/rlrazor-repro
PY=.venv/bin/python
export TASK=chem PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GSM_MAXTOK=1024
L=logs/sci.log
R=results_chem
EV=gsm8k,kl,forget,klgen,cka,klref
mark() { echo "##### $(date +%T) $1" >> $L; }
evalrun() {  # every checkpoint of runs_chem/$1, plus CKNNA on five WikiText batches
  for ck in $(ls -d runs_chem/$1/checkpoint-* | sort -V); do
    ./eval_ckpt.sh "$ck" "$R/$1/$(basename $ck)" $EV >> $L
    o=$R/$1/$(basename $ck)/cka_batches.json
    [ -f $o ] || $PY cka.py --model $ck --out $o --batches 5 >> logs/cka_batches.log 2>&1
  done
  $PY collect.py > $R/summary.md 2>> $L
}
mark waiting
while ! grep -q TIER1_DONE logs/tier1.log 2>/dev/null; do sleep 60; done
mark start

# --- data: the paper's recipe (sample a teacher until one answer matches the key), a 7B teacher
[ -f data/chem/sft_teacher7b.jsonl ] || $PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct \
  --passes 0:1,0.7:8,1.0:16 --out data/chem/sft_teacher7b.jsonl > logs/chem_teacher.log 2>&1
# reference answers on the test split, for KL along correct solutions
[ -f data/chem/ref_teacher7b_test.jsonl ] || $PY build_sft_data.py --source model --model Qwen/Qwen2.5-7B-Instruct \
  --split test --passes 0:1,0.7:8 --out data/chem/ref_teacher7b_test.jsonl > logs/chem_ref.log 2>&1
$PY build_kl_ref.py --from_rows data/chem/ref_teacher7b_test.jsonl --out data/chem/kl_samples_ref.jsonl >> $L 2>&1
# SimPO negatives: wrong answers from an external model (as on GSM8K)
[ -f data/chem/neg_ext.jsonl ] || $PY build_sft_data.py --source model --model Qwen/Qwen2.5-1.5B-Instruct \
  --want incorrect --passes 1.0:4 --out data/chem/neg_ext.jsonl > logs/chem_neg.log 2>&1
$PY make_ablation_data.py --dir data/chem >> $L 2>&1
$PY train_simpo.py --data data/chem/simpo_pairs.jsonl --out runs_chem/_simpo_margin_sum --loss sum --beta 1 --gamma 1 \
  --margin_check 1000 > logs/chem_simpo_margin.log 2>&1
mark data_done
./eval_ckpt.sh Qwen/Qwen2.5-0.5B-Instruct $R/base gsm8k >> $L
mark base_done

grpo() { n=$1; shift; mark $n
  [ -f runs_chem/$n/log_history.json ] || $PY train_grpo.py --out runs_chem/$n --micro_bs 4 --save_steps 25 "$@" > logs/chem_$n.log 2>&1
  evalrun $n; }
sft() { n=$1; shift; mark $n
  [ -f runs_chem/$n/log_history.json ] || $PY train_sft.py --data data/chem/sft_teacher7b.jsonl --out runs_chem/$n \
    --bs 16 --warmup 10 --epochs 2 --save_every 0.5 "$@" > logs/chem_$n.log 2>&1
  evalrun $n; }
simpo() { n=$1; shift; mark $n
  [ -f runs_chem/$n/log_history.json ] || $PY train_simpo.py --data data/chem/simpo_pairs.jsonl --out runs_chem/$n \
    --loss sum --beta 1 --gamma 1 --epochs 2 --save_every 0.5 "$@" > logs/chem_$n.log 2>&1
  evalrun $n; }

# priority order: the Fig. 2 / Fig. 11 frontier first, Fig. 4 algorithms after
grpo grpo_lr2e-6 --lr 2e-6 --max_steps 150
sft  sft_teacher7b_lr1e-5 --lr 1e-5
sft  sft_teacher7b_lr3e-5 --lr 3e-5
grpo grpo_lr5e-6 --lr 5e-6 --max_steps 100
sft  sft_teacher7b_lr1e-4 --lr 1e-4
grpo reinforce01_lr2e-6 --adv reinforce01 --lr 2e-6 --max_steps 100
# On GSM8K the paper-exact loss collapsed at 1e-5 and 3e-5 (answers stop terminating), so the second
# chem run goes below the paper's range.
simpo simpo_sum_lr1e-5 --lr 1e-5
simpo simpo_sum_lr1e-6 --lr 1e-6
grpo grpo_lr1e-5 --lr 1e-5 --max_steps 100
mark SCI_DONE

# extra, after the chem sweep: paper-exact SimPO on GSM8K below the paper's LR range
mark gsm8k_simpo_sum_lr1e-6
[ -f runs/simpo_sum_lr1e-6/log_history.json ] || TASK=gsm8k $PY train_simpo.py --data data/simpo_pairs.jsonl \
  --out runs/simpo_sum_lr1e-6 --loss sum --beta 1 --gamma 1 --lr 1e-6 --epochs 2 --save_every 0.5 > logs/simpo_sum_lr1e-6.log 2>&1
for ck in $(ls -d runs/simpo_sum_lr1e-6/checkpoint-* | sort -V); do
  TASK=gsm8k ./eval_ckpt.sh "$ck" "results/simpo_sum_lr1e-6/$(basename $ck)" $EV >> $L
done
TASK=gsm8k $PY collect.py > results/summary.md 2>> $L
mark EXTRA_DONE
