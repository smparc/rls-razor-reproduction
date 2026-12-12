"""ParityMNIST toy study from the paper (Sec. 4 and 6, App. B.3 and C.3), CPU only.

Reproduces: Fig. 3 (trade-off, forgetting vs KL, accuracy vs KL), Table 1 (R^2 of candidate
forgetting predictors), Fig. 9 (SFT distilled from an RL teacher) and Fig. 10 (per-step gradient
similarity vs KL change).

Setup (App. B.3): a 785-512-256-10 MLP, input = 28x28 image + task indicator (+1 parity, -1
fashion), pretrained on 500 ParityMNIST images (label = random digit of the right parity) and 500
FashionMNIST images, then fine-tuned on ParityMNIST only. New task = parity accuracy on MNIST test;
prior task = FashionMNIST test accuracy. Methods: GRPO, GRPO + 0.1 KL, SFT dist. 1 (even->0,
odd->1), SFT dist. 2 (even->{0,4}, odd->{1,5}), SFT on the oracle (minimum-KL correct) distribution,
and SFT distilled from the best RL model. Sweep: 15 learning rates log-spaced in [3e-6, 1e-3] x
{constant, cosine} with warmup x {1, 2} epochs, 8 evaluations per run.

Example:
  python mnist_razor.py --workers 10
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=10)
p.add_argument("--out", default="results_mnist")
p.add_argument("--bs", type=int, default=64)
p.add_argument("--group", type=int, default=8)
p.add_argument("--evals", type=int, default=8)
p.add_argument("--quick", action="store_true", help="tiny sweep, for testing")
p.add_argument("--pretrain_epochs", type=int, default=60,
               help="the paper does not give this; 60 trains the base to convergence")
p.add_argument("--pretrain_seed", type=int, default=0)
p.add_argument("--resample_labels", action="store_true",
               help="draw SFT labels from the target distribution afresh at every step, instead of one fixed "
                    "draw per image (the paper does not say which)")
p.add_argument("--adv", choices=["std", "mean"], default="std",
               help="RL advantage: group-normalised (r - mean) / std, or mean baseline only (as in Dr. GRPO, "
                    "which the LLM runs use); the paper does not say")
p.add_argument("--methods", nargs="+", default=None, help="subset of methods to train (default: all)")
p.add_argument("--reuse_rows", default=None,
               help="rows.jsonl whose rows for the methods not trained here are reused (e.g. the SFT runs)")
p.add_argument("--stage", choices=["all", "distill", "analyse"], default="all",
               help="distill: reuse rows.jsonl and grad_traces.json in --out, redo only the Fig. 9 study")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
LRS = np.logspace(math.log10(3e-6), math.log10(1e-3), 15).tolist()
METHODS = ["grpo", "grpo_kl", "sft1", "sft2", "oracle"]


# ---------------------------------------------------------------- data and model
def load_data():
    cache = "data/mnist_fashion.pt"
    if os.path.exists(cache):
        return torch.load(cache)
    from datasets import load_dataset

    def conv(name, split):
        ds = load_dataset(name, split=split)
        X = torch.tensor(np.stack([np.asarray(im, dtype=np.uint8).reshape(-1) for im in ds["image"]])).float() / 255
        return X, torch.tensor(ds["label"])

    d = {}
    for key, name in [("m", "ylecun/mnist"), ("f", "zalando-datasets/fashion_mnist")]:
        d[f"{key}_tr"], d[f"{key}_tr_y"] = conv(name, "train")
        d[f"{key}_te"], d[f"{key}_te_y"] = conv(name, "test")
    torch.save(d, cache)
    return d


def ind(X, v):
    return torch.cat([X, torch.full((len(X), 1), float(v))], 1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(785, 512), nn.Linear(512, 256), nn.Linear(256, 10)

    def forward(self, x, feats=False):
        h1 = F.relu(self.l1(x))
        h2 = F.relu(self.l2(h1))
        out = self.l3(h2)
        return (out, torch.cat([h1, h2], 1)) if feats else out


EVEN = torch.tensor([1.0 if d % 2 == 0 else 0.0 for d in range(10)])


def correct_set(y):
    """[N,10] indicator of labels with the same parity as digit y."""
    return (EVEN.unsqueeze(0) == EVEN[y].unsqueeze(1)).float()


D = load_data()
XM_TR, YM_TR = ind(D["m_tr"], 1), D["m_tr_y"]
XM_TE, YM_TE = ind(D["m_te"], 1), D["m_te_y"]
XF_TE, YF_TE = ind(D["f_te"], -1), D["f_te_y"]
S_TR, S_TE = correct_set(YM_TR), correct_set(YM_TE)


def pretrain():
    path = f"{args.out}/base.pt"
    if os.path.exists(path):
        m = MLP()
        m.load_state_dict(torch.load(path))
        return m
    g = torch.Generator().manual_seed(args.pretrain_seed)
    im = torch.randperm(len(XM_TR), generator=g)[:500]
    iF = torch.randperm(len(D["f_tr"]), generator=g)[:500]
    # Parity labels: a random digit with the right parity, fixed per image.
    choices = [[d for d in range(10) if d % 2 == y % 2] for y in YM_TR[im].tolist()]
    ym = torch.tensor([random.Random(i).choice(c) for i, c in enumerate(choices)])
    X = torch.cat([XM_TR[im], ind(D["f_tr"][iF], -1)])
    Y = torch.cat([ym, D["f_tr_y"][iF]])
    torch.manual_seed(args.pretrain_seed)
    m = MLP()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(args.pretrain_epochs):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), 50):
            idx = perm[b:b + 50]
            loss = F.cross_entropy(m(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(m.state_dict(), path)
    return m


@torch.no_grad()
def evaluate(m, ref):
    lm, hm = m(XM_TE, feats=True)
    pm = lm.softmax(-1)
    lf = m(XF_TE)
    new_acc = (S_TE.gather(1, pm.argmax(1, keepdim=True)).squeeze(1)).mean().item()
    prior_acc = (lf.argmax(1) == YF_TE).float().mean().item()
    p0, lp0, h0 = ref["p0"], ref["lp0"], ref["h0"]
    lpm = lm.log_softmax(-1)
    theta = torch.cat([q.flatten() for q in m.parameters()])
    d = theta - ref["theta0"]
    spec = sum(torch.linalg.matrix_norm(w.weight - w0, ord=2).item()
               for w, w0 in zip([m.l1, m.l2, m.l3], ref["W0"]))
    return {
        "new_acc": new_acc, "prior_acc": prior_acc,
        "kl_fwd": (p0 * (lp0 - lpm)).sum(1).mean().item(),
        "kl_rev": (pm * (lpm - lp0)).sum(1).mean().item(),
        "tv": 0.5 * (pm - p0).abs().sum(1).mean().item(),
        "dist_l2": (pm - p0).norm(dim=1).mean().item(),
        "w_l1": d.abs().sum().item(),
        "w_fisher_l2": (ref["fisher"] * d * d).sum().item(),
        "w_spectral": spec,
        "act_l1": (hm - h0).abs().sum(1).mean().item(),
        "act_l2": (hm - h0).norm(dim=1).mean().item(),
        # The paper does not say which layer; also each hidden layer on its own.
        "act_l1_h1": (hm - h0)[:, :512].abs().sum(1).mean().item(),
        "act_l2_h1": (hm - h0)[:, :512].norm(dim=1).mean().item(),
        "act_l1_h2": (hm - h0)[:, 512:].abs().sum(1).mean().item(),
        "act_l2_h2": (hm - h0)[:, 512:].norm(dim=1).mean().item(),
    }


def reference(base):
    with torch.no_grad():
        l0, h0 = base(XM_TE, feats=True)
    # Diagonal Fisher of the base model on prior-task inputs, y ~ pi0.
    fisher = [torch.zeros_like(q) for q in base.parameters()]
    g = torch.Generator().manual_seed(1)
    xs = ind(D["f_tr"][torch.randperm(len(D["f_tr"]), generator=g)[:2000]], -1)
    for x in xs:
        lp = base(x.unsqueeze(0)).log_softmax(-1)
        y = torch.multinomial(lp.exp().detach(), 1, generator=g).item()
        base.zero_grad()
        lp[0, y].backward()
        for f, q in zip(fisher, base.parameters()):
            f += q.grad.detach() ** 2 / len(xs)
    base.zero_grad()
    return {"p0": l0.softmax(-1), "lp0": l0.log_softmax(-1), "h0": h0,
            "theta0": torch.cat([q.detach().flatten() for q in base.parameters()]),
            "W0": [w.weight.detach().clone() for w in [base.l1, base.l2, base.l3]],
            "fisher": torch.cat([f.flatten() for f in fisher])}


# ---------------------------------------------------------------- training
def sft_targets(method, base, teacher=None):
    """[N,10] target distribution over labels for each training image."""
    par = (YM_TR % 2)
    if method == "sft1":
        return F.one_hot(par, 10).float()
    if method == "sft2":
        return 0.5 * F.one_hot(par, 10).float() + 0.5 * F.one_hot(par + 4, 10).float()
    with torch.no_grad():
        p = (teacher or base)(XM_TR).softmax(-1)
    if method == "oracle":
        p = p * S_TR
        p = p / p.sum(1, keepdim=True)
    return p


def sft_labels(method, base, teacher=None, seed=0):
    g = torch.Generator().manual_seed(seed + 7)
    y = YM_TR
    if method == "sft1":
        return (y % 2)
    if method == "sft2":
        return (y % 2) + 4 * torch.randint(0, 2, (len(y),), generator=g)
    with torch.no_grad():
        p = (teacher or base)(XM_TR).softmax(-1)
    if method == "oracle":                    # min-KL correct distribution: pi0 restricted to the parity set
        p = p * S_TR
        p = p / p.sum(1, keepdim=True)
    return torch.multinomial(p, 1, generator=g).squeeze(1)


def lr_at(step, total, base_lr, sched, warmup=50):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if sched == "constant":
        return base_lr
    return base_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def run(cfg, return_model=False, trace=None):
    torch.set_num_threads(1)
    base = MLP()
    base.load_state_dict(torch.load(f"{args.out}/base.pt"))
    ref = torch.load(f"{args.out}/ref.pt")
    torch.manual_seed(cfg["seed"])
    m = MLP()
    m.load_state_dict(base.state_dict())
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=0.0)
    method = cfg["method"]
    labels = None
    if method not in ("grpo", "grpo_kl"):
        teacher = None
        if method == "distill":
            teacher = MLP()
            teacher.load_state_dict(torch.load(cfg.get("teacher", f"{args.out}/rl_teacher.pt")))
        labels = sft_labels(method, base, teacher, cfg["seed"])
        targets = sft_targets(method, base, teacher) if args.resample_labels else None
        g_lab = torch.Generator().manual_seed(cfg["seed"] + 11)
    n = len(XM_TR)
    steps_per_epoch = n // args.bs
    total = steps_per_epoch * cfg["epochs"]
    eval_at = {round(total * (k + 1) / args.evals) for k in range(args.evals)}
    rows, step = [], 0
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(n)
        for b in range(steps_per_epoch):
            idx = perm[b * args.bs:(b + 1) * args.bs]
            x = XM_TR[idx]
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, total, cfg["lr"], cfg["sched"])
            if trace is not None:
                before = [q.detach().clone() for q in m.parameters()]
                tr_pre = trace_grads(m)
            logits = m(x)
            if labels is not None:
                y = labels[idx] if targets is None else torch.multinomial(targets[idx], 1, generator=g_lab).squeeze(1)
                loss = F.cross_entropy(logits, y)
            else:
                lp = logits.log_softmax(-1)
                ys = torch.multinomial(lp.exp().detach(), args.group, replacement=True)    # [B, G]
                r = S_TR[idx].gather(1, ys)                                               # parity reward
                adv = r - r.mean(1, keepdim=True)
                if args.adv == "std":
                    adv = adv / (r.std(1, keepdim=True) + 1e-6)
                loss = -(adv * lp.gather(1, ys)).mean()
                if method == "grpo_kl":
                    with torch.no_grad():
                        lp0 = base(x).log_softmax(-1)
                    loss = loss + 0.1 * (lp.exp() * (lp - lp0)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if trace is not None:
                trace.append(trace_step(m, before, tr_pre))
            if step in eval_at:
                rows.append({**cfg, "step": step, "epoch": step / steps_per_epoch, **evaluate(m, ref)})
    return (rows, m) if return_model else rows


# ---------------------------------------------------------------- Fig. 10 per-step study
G_IDX = torch.randperm(len(XM_TE), generator=torch.Generator().manual_seed(3))[:1000]


def trace_grads(m):
    """Gradients at the current weights of the parity loss (new task) and fashion loss (prior task)."""
    out = []
    for loss_fn in (lambda: -(m(XM_TE[G_IDX]).softmax(-1) * S_TE[G_IDX]).sum(1).log().mean(),
                    lambda: F.cross_entropy(m(XF_TE[G_IDX]), YF_TE[G_IDX])):
        m.zero_grad()
        loss_fn().backward()
        out.append(torch.cat([q.grad.flatten() for q in m.parameters()]).clone())
    m.zero_grad()
    with torch.no_grad():
        lp = m(XM_TE[G_IDX]).log_softmax(-1)
    return out + [lp]


def trace_step(m, before, pre):
    g_new, g_prior, lp_before = pre
    upd = torch.cat([(q.detach() - b).flatten() for q, b in zip(m.parameters(), before)])
    with torch.no_grad():
        lp_after = m(XM_TE[G_IDX]).log_softmax(-1)
    kl = (lp_before.exp() * (lp_before - lp_after)).sum(1).mean().item()
    cos = lambda a, b: (a @ b / (a.norm() * b.norm() + 1e-12)).item()
    return {"kl_change": kl, "cos_new": cos(upd, g_new), "cos_prior": cos(upd, g_prior)}


def grad_study(method, lr):
    trace = []
    run({"method": method, "lr": lr, "sched": "constant", "epochs": 1, "seed": 0}, trace=trace)
    return {"method": method, "lr": lr, "trace": trace}


# ---------------------------------------------------------------- analysis
def r2_quadratic(x, y):
    c = np.polyfit(x, y, 2)
    pred = np.polyval(c, x)
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def analyse(rows, grads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = [r for r in rows if r["method"] in METHODS]
    y = np.array([r["prior_acc"] for r in main])
    table = {}
    rng = np.random.default_rng(0)
    for var in ["kl_fwd", "kl_rev", "tv", "dist_l2", "w_l1", "w_fisher_l2", "w_spectral", "act_l1", "act_l2",
                "act_l1_h1", "act_l2_h1", "act_l1_h2", "act_l2_h2"]:
        if any(var not in r for r in main):
            continue
        x = np.array([r[var] for r in main])
        boots = [r2_quadratic(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(200))]
        table[var] = {"r2": r2_quadratic(x, y), "se": float(np.std(boots))}
    json.dump(table, open(f"{args.out}/table1.json", "w"), indent=2)

    colors = {"sft1": "#9ec5f2", "sft2": "#3b6fd1", "oracle": "#1aa3b5", "grpo": "#f2545b",
              "grpo_kl": "#d61f69", "distill": "#7a7a7a"}
    names = {"sft1": "SFT on dist. 1", "sft2": "SFT on dist. 2", "oracle": "SFT on optimal dist.",
             "grpo": "RL", "grpo_kl": "RL + KL reg.", "distill": "SFT from RL teacher"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for mth in METHODS:
        rr = [r for r in main if r["method"] == mth]
        na = np.array([r["new_acc"] for r in rr]) * 100
        pa = np.array([r["prior_acc"] for r in rr]) * 100
        kl = np.array([r["kl_fwd"] for r in rr])
        ax[0].scatter(na, pa, s=4, alpha=0.25, color=colors[mth])
        o = np.argsort(-na)
        fx, fy, best = [], [], -1
        for i in o:                      # upper-right Pareto envelope
            if pa[i] > best:
                best = pa[i]
                fx.append(na[i])
                fy.append(pa[i])
        ax[0].plot(fx, fy, "-", color=colors[mth], label=names[mth], lw=2)
        ax[1].scatter(kl, pa, s=4, alpha=0.4, color=colors[mth])
        ax[2].scatter(kl, na, s=4, alpha=0.4, color=colors[mth], label=names[mth])
    ax[0].set(xlabel="New task accuracy (ParityMNIST)", ylabel="Prior task (FashionMNIST)", title="Trade-off")
    ax[1].set(xlabel="Forward KL on new task", ylabel="Prior task (FashionMNIST)",
              title=f"Forgetting vs KL (quadratic R$^2$={table['kl_fwd']['r2']:.3f})")
    ax[2].set(xlabel="Forward KL on new task", ylabel="New task accuracy", title="Accuracy vs KL")
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out}/fig3_mnist.png", dpi=140)

    dist = [r for r in rows if r["method"] == "distill"]
    if dist:
        teachers = json.load(open(f"{args.out}/rl_teachers.json"))
        fig, a = plt.subplots(figsize=(6.5, 4.8))
        rl = [r for r in main if r["method"] == "grpo"]
        xs = sorted({r["new_acc"] for r in rl})
        fr = [max(r["prior_acc"] for r in rl if r["new_acc"] >= x) for x in xs]
        a.plot(np.array(xs) * 100, np.array(fr) * 100, color="#f2545b", lw=1.5, label="RL frontier")
        cmap = plt.get_cmap("viridis")
        match = {}
        for i, t in enumerate(teachers):
            c = cmap(i / max(1, len(teachers) - 1))
            st = [r for r in dist if r.get("teacher_id") == t["teacher_id"]]
            a.scatter([r["new_acc"] * 100 for r in st], [r["prior_acc"] * 100 for r in st], s=5, alpha=0.35, color=c)
            a.scatter([t["new_acc"] * 100], [t["prior_acc"] * 100], marker="*", s=260, color=c, edgecolor="k",
                      label=f"teacher {t['teacher_id']}")
            # Binomial standard errors on the 10k test sets; nearest student in SE units.
            sn = (t["new_acc"] * (1 - t["new_acc"]) / len(YM_TE)) ** 0.5
            sp = (t["prior_acc"] * (1 - t["prior_acc"]) / len(YF_TE)) ** 0.5
            d = lambda r: ((r["new_acc"] - t["new_acc"]) / sn) ** 2 + ((r["prior_acc"] - t["prior_acc"]) / sp) ** 2
            b = min(st, key=d)
            match[t["teacher_id"]] = {
                "teacher": {k: t[k] for k in ("new_acc", "prior_acc", "kl_fwd", "lr", "sched", "epochs")},
                "nearest_student": {k: b[k] for k in ("new_acc", "prior_acc", "kl_fwd", "lr", "sched", "epochs", "step")},
                "delta_new_se": (b["new_acc"] - t["new_acc"]) / sn, "delta_prior_se": (b["prior_acc"] - t["prior_acc"]) / sp,
                "within_2se_both": bool(abs(b["new_acc"] - t["new_acc"]) <= 2 * sn and abs(b["prior_acc"] - t["prior_acc"]) <= 2 * sp)}
        json.dump(match, open(f"{args.out}/fig9_match.json", "w"), indent=2)
        a.set(xlabel="New task accuracy (ParityMNIST)", ylabel="Prior task (FashionMNIST)",
              title="SFT distilled from RL teachers (dots: students)")
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{args.out}/fig9_mnist.png", dpi=140)
        print(json.dumps(match, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for gs in grads:
        tr = gs["trace"]
        kl = np.array([t["kl_change"] for t in tr])
        for a, key in zip(ax, ["cos_new", "cos_prior"]):
            c = np.array([t[key] for t in tr])
            a.scatter(kl, c, s=3, alpha=0.3, label=f"{gs['method']} lr={gs['lr']:g}")
    ax[0].set(xlabel="Per-step KL change (ParityMNIST test)", ylabel="cos(update, grad of new-task loss)")
    ax[1].set(xlabel="Per-step KL change (ParityMNIST test)", ylabel="cos(update, grad of prior-task loss)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(f"{args.out}/fig10_mnist.png", dpi=140)
    corr = {f"{g['method']}_lr{g['lr']:g}": {
        k: float(np.corrcoef([t["kl_change"] for t in g["trace"]], [t[k] for t in g["trace"]])[0, 1])
        for k in ("cos_new", "cos_prior")} for g in grads}
    json.dump(corr, open(f"{args.out}/fig10_corr.json", "w"), indent=2)
    print(json.dumps(table, indent=1))
    print(json.dumps(corr, indent=1))


if __name__ == "__main__":
    import multiprocessing as mp
    base = pretrain()
    if not os.path.exists(f"{args.out}/ref.pt"):
        torch.save(reference(base), f"{args.out}/ref.pt")
    ref = torch.load(f"{args.out}/ref.pt")
    print("base", json.dumps(evaluate(base, ref)), flush=True)
    lrs = LRS[::5] if args.quick else LRS
    cfgs = [{"method": m, "lr": lr, "sched": s, "epochs": e, "seed": 0}
            for m in (args.methods or METHODS) for lr in lrs for s in ("constant", "cosine") for e in ((1,) if args.quick else (1, 2))]
    ctx = mp.get_context("spawn")
    if args.stage == "analyse":
        analyse([json.loads(l) for l in open(f"{args.out}/rows.jsonl")], json.load(open(f"{args.out}/grad_traces.json")))
        raise SystemExit
    if args.stage == "distill":
        rows = [json.loads(l) for l in open(f"{args.out}/rows.jsonl")]
        rows = [r for r in rows if r["method"] != "distill"]
        grads = json.load(open(f"{args.out}/grad_traces.json"))
    else:
        with ctx.Pool(args.workers) as pool:
            rows = [r for rs in pool.map(run, cfgs) for r in rs]
        if args.reuse_rows:
            trained = set(args.methods or METHODS)
            rows += [r for r in map(json.loads, open(args.reuse_rows))
                     if r["method"] in METHODS and r["method"] not in trained]
    # Fig. 9 teachers: the most accurate final RL model, plus the RL models on the accuracy-forgetting
    # frontier at 93%, 95% and 97% new-task accuracy (most prior-task accuracy among those that reach it).
    finals = {}
    for r in rows:
        if r["method"] == "grpo":
            k = (r["lr"], r["sched"], r["epochs"])
            if r["step"] >= finals.get(k, {}).get("step", -1):
                finals[k] = r
    fin = list(finals.values())
    picks = {"max_acc": max(fin, key=lambda r: (r["new_acc"], r["prior_acc"]))}
    for target in (0.93, 0.95, 0.97):
        ok = [r for r in fin if r["new_acc"] >= target]
        if ok:
            picks[f"front{int(target * 100)}"] = max(ok, key=lambda r: r["prior_acc"])
    seen, teachers = set(), []
    for tid, tk in picks.items():
        key = (tk["lr"], tk["sched"], tk["epochs"])
        if key in seen:
            continue
        seen.add(key)
        t_rows, t_model = run({k: tk[k] for k in ("method", "lr", "sched", "epochs", "seed")}, return_model=True)
        path = f"{args.out}/rl_teacher_{tid}.pt"
        torch.save(t_model.state_dict(), path)
        teachers.append({**t_rows[-1], "teacher_id": tid, "path": path})
        print("teacher", tid, json.dumps({k: t_rows[-1][k] for k in ("new_acc", "prior_acc", "kl_fwd")}), flush=True)
    json.dump(teachers, open(f"{args.out}/rl_teachers.json", "w"), indent=2)
    json.dump(teachers[0], open(f"{args.out}/rl_teacher.json", "w"), indent=2)
    dcfgs = [{"method": "distill", "lr": lr, "sched": sc, "epochs": e, "seed": 0,
              "teacher": t["path"], "teacher_id": t["teacher_id"]}
             for t in teachers for lr in lrs for sc in ("constant", "cosine") for e in ((1,) if args.quick else (1, 2))]
    gcfgs = [(m, lr) for m in ("sft1", "grpo") for lr in (1e-4, 2e-4, 4e-4)]
    with ctx.Pool(args.workers) as pool:
        rows += [r for rs in pool.map(run, dcfgs) for r in rs]
        if args.stage != "distill":
            grads = pool.starmap(grad_study, gcfgs)
    with open(f"{args.out}/rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(grads, open(f"{args.out}/grad_traces.json", "w"))
    analyse(rows, grads)
    print("DONE", flush=True)
