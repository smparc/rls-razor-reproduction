#!/bin/bash
# Evaluates one checkpoint; skips parts that already have results.
# usage: ./eval_ckpt.sh CKPT_DIR RESULT_DIR [gsm8k,kl,forget]
CK=$1; OUT=$2; WHAT=${3:-gsm8k,kl,forget}
# With TASK=chem, the "gsm8k" part scores the chem test set into $OUT/chem, and the on-task KLs
# use data/chem/ samples. Everything off-task is shared.
PY=.venv/bin/python
TASK=${TASK:-gsm8k}; export TASK
if [ "$TASK" = gsm8k ]; then
  ACC=gsm8k; KLS=data/kl_samples_base.jsonl; KLREF=data/kl_samples_ref.jsonl; NREF=1319
else
  ACC=$TASK; KLS=data/$TASK/kl_samples_base.jsonl; KLREF=data/$TASK/kl_samples_ref.jsonl
  NREF=$(wc -l < $KLREF)
fi
mkdir -p "$OUT"
if [[ ,$WHAT, == *,gsm8k,* && ! -f $OUT/$ACC/summary.json ]]; then
  $PY eval_gsm8k.py --model "$CK" --out "$OUT/$ACC" --dtype float16 --max_tokens ${GSM_MAXTOK:-1024} \
    --tokenizer Qwen/Qwen2.5-0.5B-Instruct > "$OUT/$ACC.log" 2>&1
fi
if [[ ,$WHAT, == *,kl,* && ! -f $OUT/kl.json ]]; then
  $PY kl_measure.py --model "$CK" --out "$OUT/kl.json" --reverse --samples $KLS > "$OUT/kl.log" 2>&1
fi
if [[ ,$WHAT, == *,forget,* && ! -f $OUT/forget/summary.json ]]; then
  $PY eval_forgetting.py --model "$CK" --out "$OUT/forget" --mode fast --dtype float16 > "$OUT/forget.log" 2>&1
fi
if [[ ,$WHAT, == *,klgen,* && ! -f $OUT/kl_general.json ]]; then
  $PY kl_measure.py --model "$CK" --out "$OUT/kl_general.json" --prompts data/general_kl_prompts.jsonl \
    --samples data/kl_samples_general.jsonl > "$OUT/kl_general.log" 2>&1
fi
if [[ ,$WHAT, == *,klref,* && ! -f $OUT/kl_ref.json ]]; then
  $PY kl_measure.py --model "$CK" --out "$OUT/kl_ref.json" --samples $KLREF --n_prompts $NREF \
    > "$OUT/kl_ref.log" 2>&1
fi
if [[ ,$WHAT, == *,cka,* && ! -f $OUT/cka.json ]]; then
  $PY cka.py --model "$CK" --out "$OUT/cka.json" > "$OUT/cka.log" 2>&1
fi
echo "$(date +%T) evaluated $CK [$WHAT]"
