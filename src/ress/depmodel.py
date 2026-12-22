"""Copula models for daily airport states with airport-month marginals."""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats, optimize
from common import RES, airports, haversine, load_states
from risk import eval_matrix, cvar

NU_GRID = [2, 3, 4, 6, 10, 20]
SEVERE = 0.5
NEAR_KM = 300


def dist_matrix(cols):
    ap = airports()
    lat, lon = ap.lat.reindex(cols).values, ap.lon.reindex(cols).values
    return haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])


def pair_rho(F):
    X = (F.values > 0)
    p = X.mean(0).clip(1e-3, 1 - 1e-3)
    z = stats.norm.ppf(1 - p)
    n = X.shape[1]
    R = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(a + 1, n):
            pab = (X[:, a] & X[:, b]).mean()
            if X[:, a].sum() < 5 or X[:, b].sum() < 5:
                continue
            def g(r):
                return stats.multivariate_normal.cdf([-z[a], -z[b]], cov=[[1, r], [r, 1]]) - pab
            lo, hi = g(-0.9), g(0.99)
            R[a, b] = R[b, a] = optimize.brentq(g, -0.9, 0.99) if lo * hi < 0 else (0.99 if hi < 0 else -0.9)
    return R


def fit_spatial(R, D):
    iu = np.triu_indices_from(R, 1)
    r, d = R[iu], D[iu]
    ok = ~np.isnan(r)
    r, d = r[ok], d[ok]
    def loss(par):
        return ((par[0] * np.exp(-d / par[1]) + par[2] - r) ** 2).sum()
    res = optimize.minimize(loss, [0.5, 300.0, 0.05], bounds=[(0, 0.99), (10, 3000), (0, 0.5)])
    return res.x, r.mean()


_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def bvn_upper(h, k, r):
    """P(Z1 > h, Z2 > k) for standard bivariate normal with correlation r (vectorised)."""
    base = stats.norm.sf(h) * stats.norm.sf(k)
    t = 0.5 * (_GL_X[:, None] + 1) * r[None, :]
    s = 1 - t ** 2
    f = np.exp(-(h ** 2 - 2 * t * h * k + k ** 2) / (2 * s)) / np.sqrt(s)
    return base + (0.5 * r) * (_GL_W[:, None] * f).sum(0) / (2 * np.pi)


def fit_composite(F, D, exch=False):
    return fit_ordinal(F, D, exch, cuts=(0.0,))


def rho_of(par, D):
    if len(par) == 1:
        return np.full_like(D, par[0])
    if len(par) == 3:
        return np.clip(par[0] * np.exp(-D / par[1]) + par[2], -0.95, 0.95)
    return np.clip(par[0] * np.exp(-D / par[1]) + par[2] * np.exp(-D / par[3]), -0.95, 0.95)


def fit_ordinal(F, D, exch=False, cuts=(0.0, 0.5), two_scale=False):
    """Pairwise composite likelihood of ordinal airport states (0 < f, f >= cut2, ...) under a latent
    Gaussian field with airport-month thresholds and rho(d) = rho0 * exp(-d / theta) + nugget."""
    V = F.values
    months = F.index.month.values
    n = V.shape[1]
    iu = np.triu_indices(n, 1)
    K = len(cuts)
    blocks = []
    for m in np.unique(months):
        Vm = V[months == m]
        T = len(Vm)
        lev = np.zeros(Vm.shape, dtype=int)
        for j, c in enumerate(cuts):
            lev += (Vm > c) if j == 0 else (Vm >= c)
        ok = (lev > 0).any(0)
        a, b = iu[0][ok[iu[0]] & ok[iu[1]]], iu[1][ok[iu[0]] & ok[iu[1]]]
        up = np.stack([(lev >= j + 1).mean(0) for j in range(K)])
        z = stats.norm.isf(np.clip(up, 0.5 / T, 1 - 0.5 / T))
        z[up == 0] = 8.0
        cnt = np.zeros((len(a), K + 1, K + 1))
        for i in range(K + 1):
            Xi = (lev == i).astype(float)
            for j in range(K + 1):
                Xj = (lev == j).astype(float)
                cnt[:, i, j] = (Xi[:, a] * Xj[:, b]).sum(0)
        blocks.append((z[:, a], z[:, b], D[a, b], cnt))
    ZA = np.concatenate([x[0] for x in blocks], axis=1)
    ZB = np.concatenate([x[1] for x in blocks], axis=1)
    DD = np.concatenate([x[2] for x in blocks])
    CNT = np.concatenate([x[3] for x in blocks])
    PA = np.vstack([np.ones(len(DD)), stats.norm.sf(ZA)])
    PB = np.vstack([np.ones(len(DD)), stats.norm.sf(ZB)])

    def nll(par):
        r = rho_of(par, DD)
        U = np.zeros((K + 2, K + 2, len(DD)))
        for i in range(K + 1):
            for j in range(K + 1):
                if i == 0:
                    U[i, j] = PB[j]
                elif j == 0:
                    U[i, j] = PA[i]
                else:
                    U[i, j] = bvn_upper(ZA[i - 1], ZB[j - 1], r)
        ll = 0.0
        for i in range(K + 1):
            for j in range(K + 1):
                p = U[i, j] - U[i + 1, j] - U[i, j + 1] + U[i + 1, j + 1]
                ll += (CNT[:, i, j] * np.log(np.clip(p, 1e-12, None))).sum()
        return -ll

    if exch:
        res = optimize.minimize_scalar(lambda x: nll([x]), bounds=(0, 0.95), method="bounded")
        return np.array([res.x]), res.fun
    best = None
    if two_scale:
        starts, bnds = ([0.3, 80.0, 0.4, 900.0], [0.5, 150.0, 0.3, 1200.0]), [(0, 0.95), (10, 400), (0, 0.95), (300, 5000)]
    else:
        starts, bnds = ([0.5, 200.0, 0.05], [0.8, 500.0, 0.1], [0.3, 100.0, 0.0]), [(0, 0.95), (10, 3000), (0, 0.5)]
    for x0 in starts:
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bnds)
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def fit_composite_binary(F, D, exch=False):
    """Pairwise composite likelihood of joint degradation indicators with airport-month probit
    thresholds and correlation rho(d) = rho0 * exp(-d / theta) + nugget."""
    X = (F.values > 0)
    months = F.index.month.values
    n = X.shape[1]
    iu = np.triu_indices(n, 1)
    H, K, N11, N10, N01, N00, DD = [], [], [], [], [], [], []
    for m in np.unique(months):
        Xm = X[months == m].astype(float)
        T = len(Xm)
        p = Xm.mean(0)
        ok = (p > 0)
        z = stats.norm.isf(np.clip(p, 0.5 / T, 1 - 0.5 / T))
        J = Xm.T @ Xm
        sel = ok[iu[0]] & ok[iu[1]]
        a, b = iu[0][sel], iu[1][sel]
        n11 = J[a, b]
        n1a, n1b = Xm[:, a].sum(0), Xm[:, b].sum(0)
        H.append(z[a]); K.append(z[b]); DD.append(D[a, b])
        N11.append(n11); N10.append(n1a - n11); N01.append(n1b - n11); N00.append(T - n1a - n1b + n11)
    H, K, DD = map(np.concatenate, (H, K, DD))
    N11, N10, N01, N00 = map(np.concatenate, (N11, N10, N01, N00))
    pa, pb = stats.norm.sf(H), stats.norm.sf(K)

    def nll(par):
        if exch:
            r = np.full_like(DD, par[0])
        else:
            r = np.clip(par[0] * np.exp(-DD / par[1]) + par[2], -0.95, 0.95)
        p11 = np.clip(bvn_upper(H, K, r), 1e-12, None)
        p10 = np.clip(pa - p11, 1e-12, None)
        p01 = np.clip(pb - p11, 1e-12, None)
        p00 = np.clip(1 - pa - pb + p11, 1e-12, None)
        return -(N11 * np.log(p11) + N10 * np.log(p10) + N01 * np.log(p01) + N00 * np.log(p00)).sum()

    best = None
    if exch:
        res = optimize.minimize_scalar(lambda x: nll([x]), bounds=(0, 0.95), method="bounded")
        return np.array([res.x]), res.fun
    for x0 in ([0.5, 200.0, 0.05], [0.8, 500.0, 0.1], [0.3, 100.0, 0.0]):
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(0, 0.95), (10, 3000), (0, 0.5)])
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def cn_groups(cols):
    reg = {"ZB": 0, "ZY": 1, "ZS": 2, "ZG": 3, "ZH": 3, "ZJ": 3, "ZU": 4, "ZP": 4, "ZL": 5, "ZW": 6}
    return np.array([reg.get(c[:2], 7) for c in cols])


def sample(F, C, n_years, rng, nu=None, window=0, groups=None):
    months = F.index.month.values
    n = F.shape[1]
    Lc = np.linalg.cholesky(C + 1e-9 * np.eye(n))
    out = []
    for y in range(n_years):
        Z = rng.standard_normal((len(F), n)) @ Lc.T
        if nu is None:
            U = stats.norm.cdf(Z)
        else:
            if groups is None:
                W = rng.chisquare(nu, size=(len(F), 1)) / nu
            else:
                W = (rng.chisquare(nu, size=(len(F), groups.max() + 1)) / nu)[:, groups]
            U = stats.t.cdf(Z / np.sqrt(W), nu)
        G = np.zeros_like(F.values)
        for m in np.unique(months):
            idx = np.nonzero(months == m)[0]
            near_m = [((m - 1 + w) % 12) + 1 for w in range(-window, window + 1)]
            pool_idx = np.nonzero(np.isin(months, near_m))[0]
            srt = np.sort(F.values[pool_idx], axis=0)
            k = np.minimum((U[idx] * len(pool_idx)).astype(int), len(pool_idx) - 1)
            G[idx] = np.take_along_axis(srt, k, axis=0)
        out.append(pd.DataFrame(G, index=F.index, columns=F.columns))
    return out


def near_severe_rate(Gs, near):
    v = []
    for G in Gs:
        X = (G.values >= SEVERE).astype(float)
        J = X.T @ X
        v.append(J[near].sum() / len(G))
    return np.mean(v)


def build_C(n, D, par, exch=None):
    if exch is not None:
        C = np.full((n, n), exch)
    else:
        C = rho_of(np.asarray(par), D)
    np.fill_diagonal(C, 1.0)
    return C


def tail_stats(Gs, near):
    cnt = np.concatenate([(G.values > 0).sum(1) for G in Gs])
    return np.array([np.quantile(cnt, 0.95), np.quantile(cnt, 0.99), near_severe_rate(Gs, near)])


def select_nu(F, C, near, rng, window, years=4, groups=None):
    """Degrees of freedom (None = Gaussian) matching the upper quantiles of the daily count of
    degraded airports and the rate of nearby joint severe degradation."""
    obs = tail_stats([F], near)
    gaps = {}
    for nu in [None] + NU_GRID:
        sim = tail_stats(sample(F, C, years, rng, nu, window, groups), near)
        gaps[nu] = float(np.abs(sim / np.maximum(obs, 1e-9) - 1).sum())
    return min(gaps, key=gaps.get), gaps


