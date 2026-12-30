"""Temporal convolutional network and its training on hourly sequences."""

import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, time

torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 2)))


class Block(nn.Module):
    def __init__(s, c, d, causal, k=3, drop=0.1):
        super().__init__()
        s.pad = (d * (k - 1), 0) if causal else (d * (k - 1) // 2, d * (k - 1) // 2)
        s.f = nn.Conv1d(c, 2 * c, k, dilation=d)
        s.g = nn.Conv1d(c, c, 1)
        s.n = nn.BatchNorm1d(c)
        s.d = nn.Dropout(drop)

    def forward(s, x):
        a, b = s.f(Fn.pad(s.n(x), s.pad)).chunk(2, 1)
        return x + s.g(s.d(torch.tanh(a) * torch.sigmoid(b)))


class TCN(nn.Module):
    def __init__(s, n_in, n_out, c=32, dil=(1, 2, 4, 8, 16, 32), causal=True, drop=0.1):
        super().__init__()
        s.i = nn.Conv1d(n_in, c, 1)
        s.b = nn.ModuleList([Block(c, d, causal, drop=drop) for d in dil])
        s.o = nn.Sequential(nn.ReLU(), nn.Conv1d(c, c, 1), nn.ReLU(), nn.Conv1d(c, n_out, 1))

    def forward(s, x):
        h = s.i(x)
        for b in s.b:
            h = b(h)
        return s.o(h)


def fit(net, X, Y, W=None, epochs=20, crop=1440, bs=16, lr=3e-3, seed=0, wd=1e-3, steps=None, noise=0.0):
    """X [N, C, T], Y [N, K, T] soft targets with NaN where unknown, W optional [N] sequence weights."""
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    N, _, T = X.shape
    per = max(1, int(np.ceil(N * T / (bs * crop))))
    per = steps or per
    tot = epochs * per
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=tot, pct_start=0.25)
    net.train()
    p = None if W is None else W / W.sum()
    for k in range(tot):
        i = r.choice(N, bs, p=p)
        a = r.integers(0, T - crop + 1, bs)
        x = torch.stack([X[q, :, s : s + crop] for q, s in zip(i, a)])
        y = torch.stack([Y[q, :, s : s + crop] for q, s in zip(i, a)])
        if noise:
            x = x + noise * torch.randn_like(x)
        m = torch.isfinite(y)
        z = net(x)
        l = Fn.binary_cross_entropy_with_logits(z[m], y[m])
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        sch.step()
    net.eval()
    return net


@torch.no_grad()
def apply(net, X, bs=16):
    return torch.cat([net(X[i : i + bs]) for i in range(0, len(X), bs)]).numpy()


def ahead(w, hz):
    """w [S, T] hourly rain (NaN unknown) -> any rain in the next hz hours, NaN if more than a quarter of them is unknown."""
    S, T = w.shape
    k = np.isfinite(w)
    c = np.concatenate([np.zeros((S, 1)), np.cumsum(np.nan_to_num(w), 1)], 1)
    n = np.concatenate([np.zeros((S, 1)), np.cumsum(k, 1)], 1)
    a = np.minimum(np.arange(T) + 1, T)
    b = np.minimum(np.arange(T) + 1 + hz, T)
    y = (c[:, b] - c[:, a] > 0).astype(np.float32)
    y[(n[:, b] - n[:, a]) < 0.75 * hz] = np.nan
    return y
