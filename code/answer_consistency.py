"""For GSM8K eval records: how often is the boxed answer a number that never appears in the
reasoning before it? A model that learned noisy labels would box underived numbers.

usage: python answer_consistency.py NAME=RESULT_GSM8K_DIR ...
"""
import json
import sys

from common import _NUM, last_boxed, to_number

for arg in sys.argv[1:]:
    name, d = arg.split("=", 1)
    s = json.load(open(f"{d}/summary.json"))
    n = underived = nobox = 0
    for line in open(f"{d}/records.jsonl"):
        t = json.loads(line)["samples"][0]["text"]
        n += 1
        v = to_number(last_boxed(t))
        if v is None:
            nobox += 1
            continue
        nums = []
        for x in _NUM.findall(t[:t.rfind("\\boxed")]):
            try:
                nums.append(float(x.replace(",", "")))
            except ValueError:
                pass
        if not any(abs(x - v) < 1e-6 for x in nums):
            underived += 1
    print(f"{name:20s} acc {s['accuracy']:.3f}  boxed-not-derived {underived / n:.3f}  "
          f"no-box {nobox / n:.3f}  trunc {s['truncated_frac']:.3f}  len {s['mean_tokens']:.0f}")
