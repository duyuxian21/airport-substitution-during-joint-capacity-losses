"""One sensitivity variant (network and state definition chosen by environment variables):
tail-risk ratios against within-month shuffles, decomposition and tail importance ranking."""
import os
import sys
import numpy as np
import pandas as pd
from common import RES, load_states
from risk import eval_matrix, cvar
from importlib import import_module

run = import_module("04_run")
OUT = os.path.join(RES, "sens")
os.makedirs(OUT, exist_ok=True)
ALPHAS = [0.5, 0.9, 0.95, 0.99]

if __name__ == "__main__":
    label = sys.argv[1]
    R = int(os.environ.get("R_SENS", 20))
    F = load_states()
    L = eval_matrix(F)
    S = run.single_losses(F)
    rng = np.random.default_rng(20250101)
    Lsh, Ash = [], []
    for r in range(R):
        P = run.perm_index(F, rng)
        Lsh.append(eval_matrix(pd.DataFrame(run.apply_perm(F.values, P), index=F.index, columns=F.columns)))
        Ash.append(run.apply_perm(S, P).sum(1))
    rec = dict(label=label, mean_ratio=L.mean() / np.mean(Lsh))
    for a in ALPHAS:
        co, cs = cvar(L, a), np.mean([cvar(x, a) for x in Lsh])
        rec[f"ratio_{a}"] = co / cs
        rec[f"p_{a}"] = np.mean([cvar(x, a) >= co for x in Lsh])
    co, cs = cvar(L, 0.95), np.mean([cvar(x, 0.95) for x in Lsh])
    rec["agg_share_95"] = (cvar(S.sum(1), 0.95) - np.mean([cvar(x, 0.95) for x in Ash])) / (co - cs)
    ab = dict(label=label, mean_obs=L.mean(), mean_shf=np.mean(Lsh))
    for a in ALPHAS:
        ab[f"cvar{a}_obs"] = cvar(L, a)
        ab[f"cvar{a}_shf"] = np.mean([cvar(x, a) for x in Lsh])
    pd.DataFrame([ab]).to_csv(os.path.join(OUT, f"abs_{label}.csv"), index=False)
    tl = np.nonzero(L >= np.quantile(L, 0.9))[0]
    Lt, Pt = eval_matrix(F.iloc[tl], grad_k=16)
    Pt = Pt * (Lt / np.maximum(Pt.sum(1), 1e-12))[:, None]
    ti = pd.Series(Pt.mean(0), index=F.columns).sort_values(ascending=False)
    rec["top5"] = " ".join(ti.index[:5])
    ti.to_csv(os.path.join(OUT, f"ti_{label}.csv"))
    f = os.path.join(OUT, "sens.csv")
    pd.DataFrame([rec]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
    print(rec, flush=True)
