"""Base-model accuracy vs pretraining epochs, to calibrate against the paper's base model
(Fig. 3: about 68.5% on FashionMNIST and 88% on ParityMNIST)."""
import sys
sys.argv = [sys.argv[0], "--out", "/tmp/mnist_probe"] + sys.argv[1:]
import torch
import torch.nn.functional as F
import mnist_razor as M

for seed in (0, 1):
    g = torch.Generator().manual_seed(seed)
    im = torch.randperm(len(M.XM_TR), generator=g)[:500]
    iF = torch.randperm(len(M.D["f_tr"]), generator=g)[:500]
    choices = [[d for d in range(10) if d % 2 == y % 2] for y in M.YM_TR[im].tolist()]
    import random
    ym = torch.tensor([random.Random(i).choice(c) for i, c in enumerate(choices)])
    X = torch.cat([M.XM_TR[im], M.ind(M.D["f_tr"][iF], -1)])
    Y = torch.cat([ym, M.D["f_tr_y"][iF]])
    torch.manual_seed(seed)
    m = M.MLP()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(1, 61):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), 50):
            idx = perm[b:b + 50]
            loss = F.cross_entropy(m(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60):
            with torch.no_grad():
                pm = m(M.XM_TE).softmax(-1)
                new = M.S_TE.gather(1, pm.argmax(1, keepdim=True)).mean().item()
                prior = (m(M.XF_TE).argmax(1) == M.YF_TE).float().mean().item()
                ent = -(pm * pm.clamp_min(1e-12).log()).sum(1).mean().item()
            print(f"seed {seed} epoch {ep:2d}  parity {new*100:.1f}  fashion {prior*100:.1f}  parity entropy {ent:.2f}", flush=True)
