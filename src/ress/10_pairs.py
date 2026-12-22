"""Pairwise interaction ledger: for every airport pair degraded on the same day, the interaction
I_ab = L(f_a, f_b) - L(f_a) - L(f_b), accumulated under observed and within-month shuffled states."""
import os
import sys
import numpy as np
import pandas as pd
from common import RES, load_states
from risk import eval_matrix

OUT = os.path.join(RES, "pairs")
os.makedirs(OUT, exist_ok=True)


def ledger(V, S, cols):
    rows, keys = [], []
    for d in range(V.shape[0]):
        nz = np.nonzero(V[d] > 0)[0]
        for i in range(len(nz)):
            for j in range(i + 1, len(nz)):
                a, b = nz[i], nz[j]
                r = np.zeros(V.shape[1])
                r[a], r[b] = V[d, a], V[d, b]
                rows.append(r)
                keys.append((d, a, b))
    if not rows:
        return pd.Series(dtype=float)
    L2 = eval_matrix(pd.DataFrame(np.array(rows), columns=cols))
    k = np.array(keys)
    I = L2 - S[k[:, 0], k[:, 1]] - S[k[:, 0], k[:, 2]]
    return pd.DataFrame(dict(a=k[:, 1], b=k[:, 2], I=I)).groupby(["a", "b"]).I.sum()


def perm(months, n, rng):
    P = np.zeros((len(months), n), dtype=int)
    for m in np.unique(months):
        idx = np.nonzero(months == m)[0]
        for j in range(n):
            P[idx, j] = idx[rng.permutation(len(idx))]
    return P


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    region = os.environ.get("REGION", "cn")
    year = int(os.environ.get("YEAR", 2025))
    tag = {"cn": {2025: "full", 2024: "2024"}}.get(region, {}).get(year, f"{region}_full_{year}")
    z = np.load(os.path.join(RES, "core", f"core_{tag}.npz"), allow_pickle=True)
    F = load_states(year).loc[pd.to_datetime(z["days"])]
    cols = list(F.columns)
    V, S = F.values, z["S"]
    months = F.index.month.values
    if smoke:
        keep = months == 9
        V, S, months = V[keep], S[keep], months[keep]
    R = 2 if smoke else int(os.environ.get("R_PAIRS", 20))
    rng = np.random.default_rng(year)
    obs = ledger(V, S, cols).rename("obs")
    shf = []
    for r in range(R):
        P = perm(months, V.shape[1], rng)
        shf.append(ledger(np.take_along_axis(V, P, 0), np.take_along_axis(S, P, 0), cols))
        print("shuffle", r, flush=True)
    sh = (pd.concat(shf, axis=1).fillna(0).sum(1) / R).rename("shf")
    df = pd.concat([obs, sh], axis=1).fillna(0).reset_index()
    df.columns = ["a", "b", "obs", "shf"]
    df["a"] = [cols[i] for i in df.a]
    df["b"] = [cols[i] for i in df.b]
    df["delta"] = df.obs - df.shf
    df.to_csv(os.path.join(OUT, f"pairs_{region}_{year}{'_smoke' if smoke else ''}.csv"), index=False)
    print("days", len(V), "pairwise net per day", df.delta.sum() / len(V))
