"""Exact benchmark on random small networks with full enumeration of joint airport states."""
import os
import sys
import itertools
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from common import RES

OUT = os.path.join(RES, "benchmark")
os.makedirs(OUT, exist_ok=True)
N, M, LEV = 8, 12, np.array([0.0, 0.5, 1.0])
ALPHA, ETA, K_AS = 0.95, 0.5, 32
KS = [1, 2, 3]


def make_instance(seed, kind):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 2000, (N, 2))
    D = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    hubs = list(rng.choice(N, 2, replace=False))
    paths, caps, ods, q = [], [], [], []
    pairs = [p for p in itertools.combinations(range(N), 2)]
    sel = rng.choice(len(pairs), M, replace=False)
    for j, s in enumerate(sel):
        o, d = pairs[s]
        ods.append((o, d))
        q.append(rng.lognormal(0, 0.6))
        if kind == "parallel":
            near = [b for b in np.argsort(D[o]) if b != o][:2]
            P = [((o,), rng.uniform(0.5, 1.0))] + [((b,), rng.uniform(0.2, 0.6)) for b in near]
            paths.append(P)
            continue
        if kind == "series":
            h = hubs[0] if hubs[0] not in (o, d) else hubs[1]
            P = [((o, d), 1.0)] if rng.random() < 0.5 else [((o, h, d), 1.0)]
            paths.append(P)
            continue
        P = [((o, d), 1.0)]
        if kind == "mixed":
            for a in (o, d):
                near = [b for b in range(N) if b not in (o, d) and D[a, b] < 400]
                for b in near[:1]:
                    P.append((((b, d) if a == o else (o, b)), rng.uniform(0.3, 0.8)))
            for h in hubs:
                if h not in (o, d):
                    P.append(((o, h, d), rng.uniform(0.2, 0.5)))
        paths.append(P)
    return dict(D=D, xy=xy, paths=paths, q=np.array(q), hubs=hubs)


def loss_fn(inst):
    q = inst["q"]
    def L(Fm):
        cap = 1 - Fm
        tot = np.zeros(len(Fm))
        for j, P in enumerate(inst["paths"]):
            avail = np.zeros(len(Fm))
            for nodes, c in P:
                avail += c * cap[:, list(nodes)].min(1)
            tot += q[j] * np.maximum(0, 1 - avail)
        return tot / q.sum()
    return L


def joint(inst, seed):
    rng = np.random.default_rng(seed + 7)
    S = np.array(list(itertools.product(range(3), repeat=N)))
    c = rng.uniform(0, 2000, 2)
    w = np.exp(-np.hypot(*(inst["xy"] - c).T) / rng.uniform(250, 600))
    zs, pz = np.array([0, 1, 2, 3]), np.array([0.80, 0.12, 0.06, 0.02])
    base = rng.uniform(0.01, 0.04, N)
    P = np.zeros(len(S))
    for z, p in zip(zs, pz):
        p1 = np.clip(base + 0.25 * z * w, 0, 0.9)
        p2 = np.clip(0.3 * base + 0.12 * z * w, 0, 0.9)
        p1 = np.minimum(p1, 0.95 - p2)
        pr = np.stack([1 - p1 - p2, p1, p2], 1)
        P += p * np.prod(pr[np.arange(N), S], axis=1)
    marg = np.stack([[P[S[:, i] == k].sum() for k in range(3)] for i in range(N)])
    Pind = np.prod(marg[np.arange(N), S], axis=1)
    return S, P, Pind


def cvar_w(x, p, a):
    o = np.argsort(-x)
    xs, ps = x[o], p[o]
    cp = np.cumsum(ps)
    t = 1 - a
    take = np.zeros_like(p)
    take[o] = np.clip(t - (cp - ps), 0, ps)
    return (x * take).sum() / t, take


def as_shares(L, Fm):
    phi = np.zeros_like(Fm)
    eps = 1e-6
    jit = 1 + 1e-3 * np.arange(N) / N
    for t in (np.arange(K_AS) + 0.5) / K_AS:
        X = t * Fm * jit
        base = L(X)
        for i in range(N):
            Y = X.copy()
            Y[:, i] += eps * jit[i]
            phi[:, i] += (L(Y) - base) / eps * Fm[:, i] / K_AS
    return phi


def harden(Fm, sset):
    G = Fm.copy()
    if sset:
        G[:, list(sset)] *= (1 - ETA)
    return G


def run(args):
    seed, kind = args
    inst = make_instance(seed, kind)
    L = loss_fn(inst)
    S, P, Pi = joint(inst, seed)
    Fm = LEV[S]
    Ls = L(Fm)
    single = np.stack([L(np.where(np.arange(N) == i, Fm, 0)) for i in range(N)], 1)
    A = single.sum(1)
    cv, w = cvar_w(Ls, P, ALPHA)
    cvi, wi = cvar_w(Ls, Pi, ALPHA)
    ca, _ = cvar_w(A, P, ALPHA)
    cai, _ = cvar_w(A, Pi, ALPHA)
    I = Ls - A
    rec = dict(seed=seed, kind=kind, mean=P @ Ls, mean_ind=Pi @ Ls, cvar=cv, cvar_ind=cvi,
               agg=ca - cai, net=(cv - cvi) - (ca - cai), mean_net=P @ I - Pi @ I)
    phi = as_shares(L, Fm)
    rec["as_err"] = np.abs(phi.sum(1) - Ls).max()
    TI = (w[:, None] * phi).sum(0) / (1 - ALPHA)
    TIi = (wi[:, None] * phi).sum(0) / (1 - ALPHA)
    EAS = P @ phi
    RB = P @ single
    FV = np.array([(Pi @ Ls - Pi @ L(np.where(np.arange(N) == i, 0, Fm))) for i in range(N)]) / max(Pi @ Ls, 1e-12)
    CIM = []
    for i in range(N):
        mi = np.array([P[S[:, i] == k].sum() for k in range(3)])
        key = np.delete(S, i, 1) @ (3 ** np.arange(N - 1))
        rest = np.bincount(key, weights=P, minlength=3 ** (N - 1))[key]
        CIM.append(cv - cvar_w(Ls, rest * mi[S[:, i]], ALPHA)[0])
    deg = np.zeros(N)
    for j, Pth in enumerate(inst["paths"]):
        for nodes, c in Pth:
            for v in nodes:
                deg[v] += inst["q"][j] * c
    scores = dict(TI=TI, TI_IND=TIi, EAS=EAS, RBIM=RB, FV=FV, CIM=np.array(CIM), FLOW=deg)
    rec["ti_euler_err"] = abs(TI.sum() - cv)
    for k in KS:
        best = None
        vals = {}
        for sset in itertools.combinations(range(N), k):
            v = cvar_w(L(harden(Fm, sset)), P, ALPHA)[0]
            vals[sset] = v
            if best is None or v < best[1]:
                best = (sset, v)
        opt_red = cv - best[1]
        for m, sc in scores.items():
            top = tuple(sorted(np.argsort(-sc, kind="stable")[:k]))
            red = cv - vals[top]
            rec[f"eff_{m}_k{k}"] = red / opt_red if opt_red > 1e-12 else 1.0
            rec[f"hit_{m}_k{k}"] = float(top == tuple(sorted(best[0])))
    return rec


if __name__ == "__main__":
    n = 20 if "--smoke" in sys.argv else 400
    jobs = [(s, kind) for kind in ("parallel", "series", "mixed") for s in range(n)]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 30))) as ex:
        recs = list(ex.map(run, jobs, chunksize=2))
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, f"bench_{'smoke' if n == 20 else 'full'}.csv"), index=False)
    print(df.groupby("kind")[["mean", "mean_ind", "cvar", "cvar_ind", "agg", "net", "mean_net", "as_err", "ti_euler_err"]].mean().to_string())
    print("agg<0 count", (df["agg"] < -1e-12).sum(), "| net sign by kind", df.groupby("kind").net.apply(lambda x: (x > 0).mean()).to_dict())
    print("mean_net sign", df.groupby("kind").mean_net.apply(lambda x: (x > 1e-12).mean()).to_dict())
    eff = df.filter(like="eff_").mean().round(3)
    print(eff.to_string())
    print(df.filter(like="hit_").mean().round(3).to_string())
