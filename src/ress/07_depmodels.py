"""Dependence models with identical airport-month marginals: independence, exchangeable
one-factor (beta-factor analogue), spatial Gaussian copula and spatial t copula."""
import os
import sys
import numpy as np
import pandas as pd
from common import RES, load_states
from risk import eval_matrix, cvar
from depmodel import NU_GRID, NEAR_KM, dist_matrix, fit_ordinal, cn_groups, sample, near_severe_rate, build_C, select_nu, tail_stats

OUT = os.path.join(RES, "depmodels")
from us_02_network import coords


def us_dist(cols):
    oa = coords().reindex(cols)
    lat, lon = oa.latitude_deg.values, oa.longitude_deg.values
    from common import haversine
    return haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

os.makedirs(OUT, exist_ok=True)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    years = 2 if smoke else int(os.environ.get("NYEARS", 100))
    region = os.environ.get("REGION", "cn")
    year = int(os.environ.get("YEAR", 2025))
    tag = f"{region}_{year}{'_smoke' if smoke else ''}"
    F = load_states(year)
    cols = list(F.columns)
    n = len(cols)
    if region == "cn":
        D, groups = dist_matrix(cols), cn_groups(cols)
    else:
        from us_02_network import us_groups
        D, groups = us_dist(cols), us_groups(cols)
    par, nll_s = fit_ordinal(F, D)
    rx, nll_e = fit_ordinal(F, D, exch=True)
    rbar = float(rx[0])
    near = (D < NEAR_KM) & ~np.eye(n, dtype=bool)
    rng = np.random.default_rng(year)
    Cs = build_C(n, D, par)
    nu, gaps = select_nu(F, Cs, near, rng, 0, 8, groups)
    print(tag, "spatial", par.round(3), "nll", round(nll_s, 1), "| exch", round(rbar, 3), "nll", round(nll_e, 1), "| nu", nu, flush=True)
    models = {"IND": (np.eye(n), None, None), "BETA": (build_C(n, D, par, max(rbar, 0)), None, None),
              "SGAUSS": (Cs, None, None), "SGT": (Cs, nu, groups)}
    rec, keep = [], {}
    for name, (C, nn, gg) in models.items():
        Ls = []
        for y, G in enumerate(sample(F, C, years, rng, nn, 0, gg)):
            L = eval_matrix(G)
            Ls.append(L)
            st = tail_stats([G], near)
            rec.append(dict(model=name, year=y, mean=L.mean(), median=np.median(L), cvar90=cvar(L, .9),
                            cvar95=cvar(L, .95), cvar99=cvar(L, .99), amax=L.max(), cnt95=st[0], cnt99=st[1], near=st[2]))
        keep[name] = np.array(Ls)
        print(name, pd.DataFrame(rec).query("model == @name").drop(columns=["model", "year"]).mean().round(5).to_dict(), flush=True)
    np.savez_compressed(os.path.join(OUT, f"sims_{tag}.npz"), **keep)
    pd.DataFrame(rec).to_csv(os.path.join(OUT, f"depmodels_{tag}.csv"), index=False)
    pd.Series(dict(rho0=par[0], theta=par[1], nugget=par[2], nll_spatial=nll_s, rbar=rbar, nll_exch=nll_e,
                   nu=nu if nu else np.inf)).to_csv(os.path.join(OUT, f"fit_{tag}.csv"))