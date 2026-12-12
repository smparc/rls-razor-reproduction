"""Shared prompt formatting and answer checking for the new task.

The same prompt format is used for SFT data, GRPO rollouts and evaluation, so the
only thing that differs between methods is the training signal.

The task is chosen by the TASK environment variable:
  gsm8k (default)  GSM8K math word problems, numeric answer in \boxed{}.
  chem             SciKnowEval Chemistry level 3 (the paper's Science Q&A task), the 2,100
                   four-option multiple-choice questions; the answer letter goes in \boxed{}.
                   Split once, stratified by subtask, into data/chem/{train,test}.jsonl.
"""
from __future__ import annotations

import json
import os
import random
import re

TASK = os.environ.get("TASK", "gsm8k")
assert TASK in ("gsm8k", "chem"), TASK

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Appended to the user turn. Qwen's default system prompt is left in place so the
# forgetting benchmarks (which use the default chat template) see the same model.
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


CHEM_INSTRUCTION = ("Please reason step by step, and put the letter of your final answer "
                    "(A, B, C or D) within \\boxed{}.")


def build_messages(question: str) -> list[dict]:
    instr = CHEM_INSTRUCTION if TASK == "chem" else INSTRUCTION
    return [{"role": "user", "content": f"{question.strip()}\n{instr}"}]


CHEM_DIR = "data/chem"
CHEM_TEST = 600            # held-out questions; the rest are for training
CHEM_MAX_PROMPT = 400      # prompt tokens; longer questions are dropped (rollouts use a 1024-token window)


def _chem_build():
    """Writes data/chem/{train,test}.jsonl once: Chemistry L3 four-option MCQs, options appended to
    the question, gold stored as '#### {"key": letter, "opts": [...]}' so the checker can also accept
    an answer that quotes the option text instead of its letter."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    d = load_dataset("hicai-zju/SciKnowEval", split="test")
    by_sub, n_long = {}, 0
    for r in d:
        if r["domain"] != "Chemistry" or r["details"]["level"] != "L3" or r["type"] != "mcq-4-choices":
            continue
        assert r["choices"]["label"] == ["A", "B", "C", "D"] and r["answerKey"] in "ABCD"
        opts = r["choices"]["text"]
        q = r["question"].strip() + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip("ABCD", opts))
        n_tok = len(tok.apply_chat_template(build_messages(q), tokenize=True, add_generation_prompt=True))
        if n_tok > CHEM_MAX_PROMPT:
            n_long += 1
            continue
        sub = r["details"]["subtask"]
        by_sub.setdefault(sub, []).append(
            {"question": q, "answer": "#### " + json.dumps({"key": r["answerKey"], "opts": opts}),
             "subtask": sub})
    rng = random.Random(0)
    n_all = sum(len(v) for v in by_sub.values())
    train, test = [], []
    for sub in sorted(by_sub):
        rows = by_sub[sub]
        rng.shuffle(rows)
        k = round(len(rows) * CHEM_TEST / n_all)
        test += rows[:k]
        train += rows[k:]
    os.makedirs(CHEM_DIR, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(f"{CHEM_DIR}/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    json.dump({"n_mcq_kept": n_all, "n_dropped_long": n_long, "train": len(train), "test": len(test),
               "subtasks": {s: len(v) for s, v in sorted(by_sub.items())}},
              open(f"{CHEM_DIR}/split_stats.json", "w"), indent=2)


def load_task(split: str):
    """The new task's questions as a datasets.Dataset with 'question' and 'answer' columns."""
    from datasets import Dataset, load_dataset
    if TASK == "gsm8k":
        return load_dataset("openai/gsm8k", "main", split=split)
    path = f"{CHEM_DIR}/{split}.jsonl"
    if not os.path.exists(path):
        _chem_build()
    return Dataset.from_list([json.loads(l) for l in open(path)])


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, handling nested braces."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : j]
    return None


def to_number(s: str | None) -> float | None:
    """Last number in a string, ignoring $ , % and simple LaTeX wrappers."""
    if s is None:
        return None
    s = s.replace("\\!", "").replace("\\,", "").replace("\\$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r" \1 ", s)
    frac = re.search(r"\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if frac:
        try:
            return float(frac.group(1)) / float(frac.group(2))
        except (ValueError, ZeroDivisionError):
            pass
    nums = _NUM.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def gold_answer(answer_field: str):
    """Gold answers follow '####'. GSM8K: a number. chem: the JSON {"key", "opts"} as a string."""
    if TASK == "chem":
        return answer_field.split("####", 1)[1].strip()
    return to_number(answer_field.split("####")[-1])


# A bare option letter, possibly as (C), C., C) or \text{C}, optionally followed by the option text.
_LETTER = re.compile(r"^\s*(?:\\text(?:bf)?\{\s*)?\(?\s*([ABCD])\s*\)?(?=$|[\s.:,)}\]])")
_ANSWER_IS = re.compile(r"(?i:answer)\s*(?i:is)?\s*:?\s*(?i:option)?\s*\**\(?([ABCD])\b")
# Both patterns above chain several \s*, so a long run of blank space backtracks polynomially (an
# "answer" followed by 400 spaces took 39 s and hung GRPO training). Matching on text whose blank runs
# are collapsed to one space gives the same matches and captured letters, in linear time.
_WS = re.compile(r"\s+")


def _chem_norm(s: str) -> str:
    s = re.sub(r"\\text(?:bf)?\{([^}]*)\}", r"\1", s)
    return s.replace("$", "").replace(" ", "").strip().rstrip(".")


def chem_letter(pred: str | None, opts: list[str]) -> str | None:
    """The option a predicted answer picks: its letter, or the one option whose text it repeats."""
    if pred is None:
        return None
    q = _WS.sub(" ", pred)
    m = _LETTER.match(q)
    if m:
        # several different letters ("A and B", "A, B, C, D") pick nothing
        others = set(re.findall(r"(?<![\w=#()\[\]])([ABCD])(?![\w=#()\[\]])", q[m.end():])) - {m.group(1)}
        return None if others else m.group(1)
    p = _chem_norm(pred)
    hits = [L for L, o in zip("ABCD", opts) if _chem_norm(o) == p]
    if len(hits) != 1:
        try:
            pv = float(p)
            hits = [L for L, o in zip("ABCD", opts)
                    if re.fullmatch(r"-?[\d.]+", _chem_norm(o)) and abs(float(_chem_norm(o)) - pv) <= 1e-9 * max(1, abs(pv))]
        except ValueError:
            pass
    return hits[0] if len(hits) == 1 else None


def extract_pred(text: str):
    """Returns (prediction, how). Prefers the last \\boxed{}; falls back to the last number
    (GSM8K) or the last 'answer is X' (chem). For chem the prediction is the raw boxed text."""
    if TASK == "chem":
        boxed = last_boxed(text)
        if boxed is not None:
            return boxed.strip(), "boxed"
        m = list(_ANSWER_IS.finditer(_WS.sub(" ", text)))
        return (m[-1].group(1), "fallback") if m else (None, "none")
    boxed = last_boxed(text)
    if boxed is not None:
        val = to_number(boxed)
        if val is not None:
            return val, "boxed"
    val = to_number(text)
    return val, ("last_number" if val is not None else "none")


def is_correct(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    if TASK == "chem":
        g = json.loads(gold)
        return chem_letter(pred, g["opts"]) == g["key"]
    return abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))


if __name__ == "__main__":
    # Quick self-test of the answer checker.
    cases = [
        ("so the total is \\boxed{1,234}.", 1234.0, "boxed"),
        ("answer: \\boxed{\\$18.50}", 18.5, "boxed"),
        ("\\boxed{18 \\text{ dollars}}", 18.0, "boxed"),
        ("\\boxed{\\frac{3}{4}}", 0.75, "boxed"),
        ("He has 5 apples, then 7. The answer is 12", 12.0, "last_number"),
        ("no numbers here", None, "none"),
    ]
    if TASK == "gsm8k":
        for text, want, how in cases:
            got, got_how = extract_pred(text)
            assert got == want and got_how == how, (text, got, got_how)
        assert gold_answer("blah <<2*3=6>>6\n#### 1,000") == 1000.0
    opts = ["63", "18", "C=CC=C", "-2.943"]
    for pred, want in [("B", "B"), ("(B)", "B"), ("\\text{B}", "B"), ("B. 18", "B"), ("B) 18", "B"),
                       ("18", "B"), ("18.0", "B"), ("C=CC=C", "C"), ("-2.943", "D"), ("E", None),
                       ("CCO", None), ("Both", None), ("A and B", None), ("A, B, C, D", None),
                       ("C. C=CC=C", "C")]:
        assert chem_letter(pred, opts) == want, (pred, chem_letter(pred, opts), want)
    print("common.py self-test passed")
