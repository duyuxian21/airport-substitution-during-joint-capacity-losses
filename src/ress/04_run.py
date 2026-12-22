"""Full computation: observed loss, Aumann-Shapley shares, single-airport losses,
and within-month shuffles that keep every airport-month marginal fixed."""
import os
import sys
import time
import numpy as np
import pandas as pd
from common import RES, load_states
from risk import eval_matrix, cvar

OUT = os.path.join(RES, "core")
os.makedirs(OUT, exist_ok=True)
K_AS = 16
R_SHF = 200
R_TAIL = 50
TAIL = 0.90


def perm_index(F, rng):
    P = np.zeros(F.shape, dtype=int)
    for _, idx in F.groupby(F.index.month).indices.items():
        for j in range(F.shape[1]):
            P[idx, j] = idx[rng.permutation(len(idx))]
    return P


def apply_perm(X, P):
    return np.take_along_axis(np.asarray(X), P, axis=0)


def single_losses(F):
    vals = F.values
    days, cols = np.nonzero(vals > 0)
    G = pd.DataFrame(0.0, index=range(len(days)), columns=F.columns)
    for r, (d, j) in enumerate(zip(days, cols)):
        G.iat[r, j] = vals[d, j]
    Ls = eval_matrix(G)
    S = np.zeros(vals.shape)
    S[days, cols] = Ls
    return S


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    F = load_states()
    if smoke:
        F = F[F.index.month == 9]
    year = os.environ.get("YEAR", "2025")
    region = os.environ.get("REGION", "cn")
    tag = "smoke" if smoke else ("full" if year == "2025" else year)
    if region != "cn":
        tag = f"{region}_{'smoke' if smoke else 'full'}_{year}"
    if year != "2025" or region != "cn":
        R_SHF, R_TAIL = int(os.environ.get("R_SHF", 20)), int(os.environ.get("R_TAIL", 20))
    t0 = time.time()
    L, PHI = eval_matrix(F, grad_k=K_AS)
    print(f"observed done {time.time()-t0:.0f}s; AS additivity max abs err {np.abs(PHI.sum(1)-L).max():.2e}, rel {np.abs(PHI.sum(1)-L).sum()/L.sum():.3%}")
    S = single_losses(F)
    print(f"single done {time.time()-t0:.0f}s")
    rng = np.random.default_rng(20250101)
    R = 3 if smoke else R_SHF
    Lsh, Ash, Psh = [], [], []
    for r in range(R):
        P = perm_index(F, rng)
        G = pd.DataFrame(apply_perm(F.values, P), index=F.index, columns=F.columns)
        Lsh.append(eval_matrix(G))
        Ash.append(apply_perm(S, P).sum(1))
        Psh.append(P)
        print(f"shuffle {r} {time.time()-t0:.0f}s CVaR95 {cvar(Lsh[-1], .95):.5f}")
    Lsh = np.array(Lsh)
    TI0 = []
    for r in range(min(R_TAIL, R)):
        thr = np.quantile(Lsh[r], TAIL)
        days = np.nonzero(Lsh[r] >= thr)[0]
        G = pd.DataFrame(apply_perm(F.values, Psh[r])[days], index=F.index[days], columns=F.columns)
        Lt, Pt = eval_matrix(G, grad_k=K_AS)
        TI0.append(Pt.mean(0))
        print(f"tail AS shuffle {r} {time.time()-t0:.0f}s")
    np.savez_compressed(os.path.join(OUT, f"core_{tag}.npz"), L=L, PHI=PHI, S=S, Lsh=Lsh,
                        Ash=np.array(Ash), Psh=np.array(Psh), TI0=np.array(TI0),
                        days=F.index.astype(str).values, cols=np.array(F.columns))
    A = S.sum(1)
    for n, x in [("obs", L), ("shf", Lsh.ravel())]:
        print(n, f"mean {x.mean():.5f} CVaR95 {cvar(x,.95):.5f}")
    print("additive obs CVaR95", cvar(A, .95), "shf", np.mean([cvar(a, .95) for a in Ash]))
    print("done", time.time() - t0)

