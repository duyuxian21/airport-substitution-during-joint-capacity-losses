"""Parallel evaluation of daily network loss for state matrices."""
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor

_M = None
_POOL = None
_POOL_N = 0


def _init():
    global _M
    from lp import DayLP
    _M = DayLP()


def _one(args):
    cols, frow, grad_k, footprint = args
    sv = _M.vec({a: 1 - f for a, f in zip(cols, frow)})
    L, _ = _M.solve(sv, footprint=footprint)
    if grad_k <= 0:
        return L, None
    fv = 1 - sv
    phi = np.zeros(_M.nN)
    for t in (np.arange(grad_k) + 0.5) / grad_k:
        _, g = _M.solve(1 - t * fv, True, footprint=footprint)
        phi += -g * fv / grad_k
    idx = [_M.nid[a] for a in cols]
    return L, phi[idx]


def workers():
    return int(os.environ.get("NPROC", max(1, min(30, (os.cpu_count() or 2) - 2))))


def pool(n):
    global _POOL, _POOL_N
    if _POOL is None or _POOL_N != n:
        if _POOL is not None:
            _POOL.shutdown()
        _POOL, _POOL_N = ProcessPoolExecutor(n, initializer=_init), n
    return _POOL


def eval_matrix(F, grad_k=0, nproc=None, footprints=None):
    """F: DataFrame days x airports of f. Returns losses (and Aumann-Shapley shares if grad_k>0)."""
    cols = list(F.columns)
    jobs = [(cols, F.values[i], grad_k, None if footprints is None else footprints[i]) for i in range(len(F))]
    order = np.argsort(-(F.values > 0).sum(axis=1))
    out = [None] * len(F)
    ex = pool(nproc or workers())
    for i, r in zip(order, ex.map(_one, [jobs[i] for i in order], chunksize=1)):
        out[i] = r
    L = np.array([o[0] for o in out])
    if grad_k <= 0:
        return L
    return L, np.vstack([o[1] for o in out])


def shuffle_within_month(F, rng):
    G = F.copy()
    for _, idx in F.groupby(F.index.month).groups.items():
        block = F.loc[idx].values
        perm = np.column_stack([rng.permutation(len(idx)) for _ in range(block.shape[1])])
        G.loc[idx] = np.take_along_axis(block, perm, axis=0)
    return G


def cvar(x, a):
    x = np.sort(np.asarray(x))[::-1]
    k = (1 - a) * len(x)
    n = int(np.floor(k))
    return (x[:n].sum() + (k - n) * (x[n] if n < len(x) else 0)) / k


