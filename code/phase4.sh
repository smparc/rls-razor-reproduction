#!/bin/bash
# Phase 4: the paper results not yet covered (see the report's reproduction table).
cd ~/rlrazor-repro
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/phase4.log
mark() { echo "##### $(date +%T) $1" >> $L; }
ALL=gsm8k,kl,forget,klgen,cka
ev() { for ck in $(ls -d runs/$1/checkpoint-* | sort -V); do ./eval_ckpt.sh "$ck" "results/$1/$(basename $ck)" $ALL >> $L; done; }
sft() { n=$1; shift; mark "$n"; $PY train_sft.py --out "runs/$n" --epochs 2 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
grpo() { n=$1; shift; mark "$n"; $PY train_grpo.py --out "runs/$n" --max_steps 100 --micro_bs 4 "$@" > "logs/$n.log" 2>&1; ev "$n"; }
simpo() { n=$1; shift; mark "$n"; $PY train_simpo.py --out "runs/$n" "$@" > "logs/$n.log" 2>&1; ev "$n"; }
stats() { python3 -c "import json;d=json.load(open('data/$1_stats.json'));print('$1', d['n_rows'], round(d['coverage'],3))" >> $L; }
until grep -q PHASE3B_DONE logs/phase3b.log 2>/dev/null; do sleep 60; done
mark start

# ---- data
mark data
# Paper-style SFT data: long chain-of-thought from an R1 model (the paper used DeepSeek-R1).
$PY build_sft_data.py --source model --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --passes 0.6:2,0.6:6 \
  --top_p 0.95 --max_tokens 1800 --out data/sft_r1distill.jsonl > logs/build_r1distill.log 2>&1; stats sft_r1distill
$PY - >> $L 2>&1 <<'PYEOF'
import json
rows = [json.loads(l) for l in open("data/sft_r1distill.jsonl")]
for r in rows:                       # the R1 template opens <think> in the prompt; keep it in the target
    t = r["completion"][0]["content"]
    if "</think>" in t and "<think>" not in t:
        r["completion"][0]["content"] = "<think>\n" + t
with open("data/sft_r1distill.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("r1distill rows", len(rows), "mean tokens", sum(r["n_tokens"] for r in rows) / len(rows))
PYEOF
$PY build_sft_data.py --source model --model Qwen/Qwen2.5-1.5B-Instruct --want incorrect --passes 1.0:2,1.0:6 \
  --out data/neg_ext.jsonl > logs/build_neg_ext.log 2>&1; stats neg_ext
$PY build_sft_data.py --source model --model Qwen/Qwen2.5-0.5B-Instruct --want incorrect --passes 1.0:2,1.0:4 \
  --out data/neg_self.jsonl > logs/build_neg_self.log 2>&1; stats neg_self
$PY build_sft_data.py --source model --model runs/grpo_lr3e-6/checkpoint-200 --passes 1.0:4,1.0:8 \
  --out data/sft_rldistill.jsonl > logs/build_rldistill.log 2>&1; stats sft_rldistill
$PY make_ablation_data.py --p 0.4 >> $L 2>&1

# ---- smoke tests of the new code paths (thrown away)
$PY train_grpo.py --out runs/_smoke_r01 --lr 2e-6 --max_steps 2 --save_steps 100 --micro_bs 4 --adv reinforce01 \
  > logs/_smoke_r01.log 2>&1 && mark "smoke reinforce01 ok" || mark "SMOKE REINFORCE01 FAILED"
$PY train_simpo.py --data data/simpo_pairs.jsonl --out runs/_smoke_simpo --lr 1e-6 --epochs 0.02 \
  > logs/_smoke_simpo.log 2>&1 && mark "smoke simpo ok" || mark "SMOKE SIMPO FAILED"
$PY cka.py --model Qwen/Qwen2.5-0.5B-Instruct --out results_diag/cka_base_vs_base.json >> $L 2>&1
rm -rf runs/_smoke_r01 runs/_smoke_simpo

# ---- 1. positive control: the same SFT pipeline on the pretrained (non-instruct) model
mark posctl
$PY eval_gsm8k.py --model Qwen/Qwen2.5-0.5B --tokenizer Qwen/Qwen2.5-0.5B-Instruct --out results_diag/pretrained/gsm8k \
  --dtype float16 > logs/diag_pretrained.log 2>&1
$PY train_sft.py --model Qwen/Qwen2.5-0.5B --out runs_diag/posctl_lr1e-5 --data data/sft_teacher7b.jsonl --lr 1e-5 \
  --epochs 2 --save_every 1.0 > logs/posctl.log 2>&1
for ck in $(ls -d runs_diag/posctl_lr1e-5/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results_diag/posctl/$(basename $ck)" gsm8k >> $L
done
# ---- 2. SFT on R1-style data (the paper's SFT data source)
export GSM_MAXTOK=2048
sft sft_r1distill_lr1e-5 --data data/sft_r1distill.jsonl --lr 1e-5 --save_every 0.5 --max_length 2048 --micro_bs 2
sft sft_r1distill_lr3e-5 --data data/sft_r1distill.jsonl --lr 3e-5 --save_every 0.5 --max_length 2048 --micro_bs 2
export GSM_MAXTOK=1024
# ---- 3. on-policy without negatives: 1-0 REINFORCE (Fig. 4)
grpo reinforce01_lr2e-6 --lr 2e-6 --save_steps 25 --adv reinforce01
# ---- 4. offline with negatives: SimPO (Fig. 4)
simpo simpo_lr1e-6 --data data/simpo_pairs.jsonl --lr 1e-6
simpo simpo_lr1e-5 --data data/simpo_pairs.jsonl --lr 1e-5
# ---- 5. SFT on an RL model's own correct answers (Fig. 9 analogue)
sft sft_rldistill_lr1e-5 --data data/sft_rldistill.jsonl --lr 1e-5 --save_every 1.0
# ---- 6. cosine schedule (the paper sweeps constant and cosine)
sft sft_teacher7b_cos_lr1e-5 --data data/sft_teacher7b.jsonl --lr 1e-5 --sched cosine --save_every 1.0
# ---- 7. second seeds of the key runs
grpo grpo_lr2e-6_s1 --lr 2e-6 --save_steps 50 --seed 1
sft sft_teacher7b_lr1e-5_s1 --data data/sft_teacher7b.jsonl --lr 1e-5 --save_every 1.0 --seed 1
# ---- 8. SFT counterpart of flipped rewards (Q2)
sft sft_self_flip0.4_lr1e-5 --data data/sft_self_flip0.4.jsonl --lr 1e-5 --save_every 1.0
# ---- 9. off-task KL and representation similarity for every checkpoint; weight stats on CPU
mark "klgen+cka"
for ck in $(ls -d runs/*/checkpoint-* | sort -V); do
  ./eval_ckpt.sh "$ck" "results/$(basename $(dirname $ck))/$(basename $ck)" klgen,cka >> $L
done
CUDA_VISIBLE_DEVICES= $PY weight_stats.py runs/*/checkpoint-* > logs/weight_stats.log 2>&1
$PY collect.py > results/summary.md && $PY plot.py >> $L 2>&1
mark PHASE4_DONE
