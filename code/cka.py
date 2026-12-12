"""Representation similarity to the base model on unrelated text (paper App. C.1, Fig. 7).

Features: mean-pooled last-layer hidden states on 500 Wikipedia paragraphs (WikiText-103
validation). Similarity: CKNNA (Huh et al. 2024; CKA restricted to mutual k-nearest-neighbour
pairs, k=10), plus plain linear CKA. Base features are cached.

Example:
  python cka.py --model runs/grpo_lr2e-6/checkpoint-100 --out results/grpo_lr2e-6/checkpoint-100/cka.json
"""
import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=500)
p.add_argument("--k", type=int, default=10)
p.add_argument("--cache", default="data/cka_base_feats.pt")
p.add_argument("--batches", type=int, default=1,
               help="score on this many disjoint batches of n paragraphs (WikiText-103 validation, then test); batch 0 is the default set")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL_ID)


def paragraphs():
    out = []
    for split in ("validation", "test"):
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
        for t in ds["text"]:
            t = t.strip()
            if not t or t.startswith("="):
                continue
            if 40 <= len(t.split()) <= 200:
                out.append(t)
            if len(out) == args.n * args.batches:
                return out
    return out


@torch.no_grad()
def features(path, texts):
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    feats = []
    for b in range(0, len(texts), 16):
        enc = tok(texts[b:b + 16], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        h = m(**enc, output_hidden_states=True).hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        feats.append(((h * mask).sum(1) / mask.sum(1)).cpu())
    del m
    torch.cuda.empty_cache()
    return torch.cat(feats)


def center(K):
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype) - torch.full((n, n), 1.0 / n, dtype=K.dtype)
    return H @ K @ H


def knn_mask(K, k):
    S = K.clone()
    S.fill_diagonal_(-float("inf"))
    idx = S.topk(k, dim=1).indices
    M = torch.zeros_like(K)
    M.scatter_(1, idx, 1.0)
    return M


def hsic_unbiased(K, L):
    """Unbiased HSIC (Song et al., 2012), as in Huh et al.'s platonic-rep code."""
    m = K.shape[0]
    Kt, Lt = K.clone().fill_diagonal_(0), L.clone().fill_diagonal_(0)
    v = (Kt * Lt.T).sum() + Kt.sum() * Lt.sum() / ((m - 1) * (m - 2)) - 2 * (Kt @ Lt).sum() / (m - 2)
    return v / (m * (m - 3))


def cknna_ref(K, L, k):
    """CKNNA as implemented by Huh et al. (2024): each self-similarity term uses that space's own
    k-NN mask. The paper cites this implementation."""
    def sim(A, B):
        M = knn_mask(A, k) * knn_mask(B, k)
        return hsic_unbiased(M * A, M * B)
    return (sim(K, L) / (sim(K, K) * sim(L, L)).sqrt()).item()


def similarity(X, Y, k):
    X = torch.nn.functional.normalize(X.double(), dim=1)
    Y = torch.nn.functional.normalize(Y.double(), dim=1)
    K, L = X @ X.T, Y @ Y.T
    Kc, Lc = center(K), center(L)
    cka = (Kc * Lc).sum() / ((Kc * Kc).sum() * (Lc * Lc).sum()).sqrt()
    # The paper's appendix formula, with the joint mutual-k-NN mask in every term. Its random
    # baseline is high (about 0.8 for shuffled features), so it is kept only as a secondary number.
    a = knn_mask(K, k) * knn_mask(L, k)
    joint = (a * Kc * Lc).sum() / ((a * Kc * Kc).sum() * (a * Lc * Lc).sum()).sqrt()
    return cka.item(), cknna_ref(K, L, k), joint.item()


texts = paragraphs()
cache = args.cache if args.batches == 1 else args.cache.replace(".pt", f"_b{args.batches}.pt")
if os.path.exists(cache):
    base = torch.load(cache)
else:
    base = features(MODEL_ID, texts)
    torch.save(base, cache)
feat = features(args.model, texts)
if args.batches > 1:
    res = []
    for b in range(len(texts) // args.n):
        sl = slice(b * args.n, (b + 1) * args.n)
        c, r, j = similarity(base[sl], feat[sl], args.k)
        res.append({"cka": c, "cknna": r, "cknna_joint": j})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"model": args.model, "n": args.n, "k": args.k, "n_texts": len(texts), "batches": res},
              open(args.out, "w"), indent=2)
    print(json.dumps([round(x["cknna"], 4) for x in res]))
    raise SystemExit
cka, cknna, cknna_joint = similarity(base, feat, args.k)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump({"model": args.model, "n": len(texts), "k": args.k, "cka": cka, "cknna": cknna, "cknna_joint": cknna_joint},
          open(args.out, "w"), indent=2)
print(json.dumps({"cka": cka, "cknna": cknna, "cknna_joint": cknna_joint}))
