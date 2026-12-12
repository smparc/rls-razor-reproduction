"""SimPO: the paper's "offline objective with negative examples" (Sec. 5.1, Fig. 4).

loss = -log sigmoid(beta * (avg_logp(y_w|x) - avg_logp(y_l|x)) - gamma)
(length-normalised log-likelihoods, as in Meng et al. 2024; no reference model).
Positives are the teacher SFT answers, negatives are incorrect answers from an external model.

Example:
  python train_simpo.py --data data/simpo_pairs.jsonl --out runs/simpo_lr1e-6 --lr 1e-6
"""
import argparse
import json
import math
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="jsonl with prompt (messages), chosen, rejected (texts)")
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=1e-6)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--bs", type=int, default=32, help="pairs per optimizer step")
p.add_argument("--micro_bs", type=int, default=2, help="pairs per forward pass")
p.add_argument("--warmup", type=int, default=50)
p.add_argument("--beta", type=float, default=2.0)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--save_every", type=float, default=1.0, help="epochs")
p.add_argument("--max_length", type=int, default=1024)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--loss", choices=["avg", "sum"], default="avg",
               help="avg: SimPO paper (length-normalised log-probs); sum: RL's Razor Sec. 5.1, log sigmoid(log pi(y_w) - log pi(y_l) - 1), use with --beta 1 --gamma 1")
p.add_argument("--margin_check", type=int, default=0,
               help="report the base model's chosen-minus-rejected margins on this many pairs, then exit")
args = p.parse_args()

torch.manual_seed(args.seed)
random.seed(args.seed)
tok = AutoTokenizer.from_pretrained(MODEL_ID)


def ids(x):
    return list(x["input_ids"]) if hasattr(x, "keys") else list(x)


def encode(prompt, completion):
    """(input_ids, number of prompt tokens), using the same chat template as SFT/eval."""
    p_ids = ids(tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True))
    full = ids(tok.apply_chat_template(prompt + [{"role": "assistant", "content": completion}], tokenize=True))
    assert full[:len(p_ids)] == p_ids
    return full[:args.max_length], len(p_ids)


pairs = []
for line in open(args.data):
    r = json.loads(line)
    pairs.append((encode(r["prompt"], r["chosen"]), encode(r["prompt"], r["rejected"])))
print(f"{len(pairs)} pairs", flush=True)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").cuda()
model.gradient_checkpointing_enable()
model.config.use_cache = False
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")
accum = args.bs // args.micro_bs
steps_per_epoch = math.ceil(len(pairs) / args.bs)
total_steps = round(steps_per_epoch * args.epochs)
save_steps = max(1, round(steps_per_epoch * args.save_every))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))


def avg_logps(seqs):
    """Mean log-prob of completion tokens for each (ids, n_prompt)."""
    L = max(len(s) for s, _ in seqs)
    inp = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for j, (s, n_p) in enumerate(seqs):
        inp[j, :len(s)] = torch.tensor(s)
        att[j, :len(s)] = 1
        lab[j, n_p:len(s)] = torch.tensor(s[n_p:])
    inp, att, lab = inp.cuda(), att.cuda(), lab.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=inp, attention_mask=att).logits[:, :-1]
    lab = lab[:, 1:]
    nll = F.cross_entropy(logits.float().transpose(1, 2), lab, ignore_index=-100, reduction="none")
    mask = (lab != -100).float()
    tot = -(nll * mask).sum(1)
    return tot if args.loss == "sum" else tot / mask.sum(1).clamp(min=1)


if args.margin_check:
    model.eval()
    ms = []
    with torch.no_grad():
        for b in range(0, min(args.margin_check, len(pairs)), args.micro_bs):
            mb = pairs[b:b + args.micro_bs]
            lp = avg_logps([c for c, _ in mb] + [r for _, r in mb])
            ms += (lp[:len(mb)] - lp[len(mb):]).tolist()
    ms = torch.tensor(ms)
    res = {"loss": args.loss, "beta": args.beta, "gamma": args.gamma, "n": len(ms), "mean": ms.mean().item(),
           **{f"q{int(q * 100)}": ms.quantile(q).item() for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
           "frac_margin_met": (args.beta * ms - args.gamma > 0).float().mean().item()}
    print(json.dumps(res), flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "margin_check.json"), "w"), indent=2)
    raise SystemExit

log, step, order = [], 0, []
model.train()
while step < total_steps:
    if len(order) < args.bs:
        perm = list(range(len(pairs)))
        random.shuffle(perm)
        order += perm
    batch, order = order[:args.bs], order[args.bs:]
    stats = {"loss": 0.0, "margin": 0.0, "acc": 0.0}
    for m in range(accum):
        mb = [pairs[i] for i in batch[m * args.micro_bs:(m + 1) * args.micro_bs]]
        lp = avg_logps([c for c, _ in mb] + [r for _, r in mb])
        lw, ll = lp[:len(mb)], lp[len(mb):]
        loss = -F.logsigmoid(args.beta * (lw - ll) - args.gamma).mean()
        scaler.scale(loss / accum).backward()
        stats["loss"] += loss.item() / accum
        stats["margin"] += (lw - ll).mean().item() / accum
        stats["acc"] += (lw > ll).float().mean().item() / accum
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    sched.step()
    step += 1
    if step % 10 == 0:
        log.append({"step": step, "grad_norm": gn, "lr": sched.get_last_lr()[0], **stats})
        print(json.dumps(log[-1]), flush=True)
    if step % save_steps == 0 or step == total_steps:
        ck = os.path.join(args.out, f"checkpoint-{step}")
        model.save_pretrained(ck)
        tok.save_pretrained(ck)

with open(os.path.join(args.out, "run_config.json"), "w") as f:
    json.dump({**vars(args), "n_pairs": len(pairs), "steps_per_epoch": steps_per_epoch,
               "save_steps": save_steps}, f, indent=2)
with open(os.path.join(args.out, "log_history.json"), "w") as f:
    json.dump(log, f, indent=2)
print("DONE", args.out, flush=True)
