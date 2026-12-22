"""Daily served-demand LP of the capacitated multilayer flow network.

Legs outside the disruption footprint retain their direct demand and offer spare seats.
The LP is built only for legs touching degraded airports.
"""
import os
import pickle
import numpy as np
import scipy.sparse as sp
import highspy
from common import PROC

TOL = 1e-9


class DayLP:
    def __init__(self, net=None):
        if net is None:
            with open(os.path.join(PROC, os.environ.get("NETWORK", "network.pkl")), "rb") as fh:
                net = pickle.load(fh)
        self.net = net
        legs = net["legs"]
        self.nodes = net["nodes"]
        self.nid = {a: i for i, a in enumerate(self.nodes)}
        self.nN = len(self.nodes)
        self.nE = len(legs)
        self.n = legs.n.values.astype(float)
        self.c = legs.cap.values.astype(float)
        self.q = legs.q.values.astype(float)
        self.Q = self.q.sum()
        self.src = legs.src.map(self.nid).values
        self.dst = legs.dst.map(self.nid).values
        self.spare = np.maximum(self.c * self.n - self.q, 0.0)
        self.Nbase = np.bincount(self.src, self.n, self.nN) + np.bincount(self.dst, self.n, self.nN)
        self.pod = np.asarray(net["p_od"])
        self.paths_of = [[] for _ in range(self.nE)]
        for p, od in enumerate(self.pod):
            self.paths_of[od].append(p)
        self.p_legs = net["p_legs"]
        self.legs_at = [[] for _ in range(self.nN)]
        for e in range(self.nE):
            self.legs_at[self.src[e]].append(e)
            self.legs_at[self.dst[e]].append(e)

    def vec(self, s):
        new = np.ones(self.nN)
        for a, v in s.items():
            i = self.nid.get(a)
            if i is not None:
                new[i] = v
        return new

    def solve(self, svec, want_grad=False, footprint=None):
        """svec: capacity fraction per node. Returns (unserved share, dL/ds over nodes)."""
        D = np.nonzero(svec < 1.0 - TOL)[0]
        if footprint is not None:
            active = np.asarray([self.nid[code] for code in footprint], dtype=int)
            if not np.isin(D, active).all():
                raise ValueError('The operational footprint must contain every impaired airport')
            D = np.unique(active)
        grad = np.zeros(self.nN)
        if len(D) == 0:
            return 0.0, grad
        aff = sorted({e for a in D for e in self.legs_at[a]})
        ycol = {e: j for j, e in enumerate(aff)}
        xs = [p for od in aff for p in self.paths_of[od]]
        nY, nX = len(aff), len(xs)
        used = sorted({k for p in xs for k in self.p_legs[p]})
        lrow = {k: i for i, k in enumerate(used)}
        nD = len(D)
        rows, cols, vals = [], [], []
        for r, a in enumerate(D):
            for e in self.legs_at[a]:
                rows.append(r)
                cols.append(ycol[e])
                vals.append(1.0)
        for j, p in enumerate(xs):
            for k in self.p_legs[p]:
                rows.append(nD + lrow[k])
                cols.append(nY + j)
                vals.append(1.0)
        for k in used:
            if k in ycol:
                rows.append(nD + lrow[k])
                cols.append(ycol[k])
                vals.append(-self.c[k])
        base_dem = nD + len(used)
        odrow = {od: i for i, od in enumerate(aff)}
        for j, p in enumerate(xs):
            rows.append(base_dem + odrow[self.pod[p]])
            cols.append(nY + j)
            vals.append(1.0)
        nR = base_dem + len(aff)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(nR, nY + nX))
        inf = highspy.kHighsInf
        rup = np.concatenate([svec[D] * self.Nbase[D],
                              np.array([0.0 if k in ycol else self.spare[k] for k in used]),
                              self.q[aff]])
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = nY + nX, nR
        lp.col_cost_ = np.concatenate([np.zeros(nY), -np.ones(nX)])
        lp.col_lower_ = np.zeros(nY + nX)
        lp.col_upper_ = np.concatenate([self.n[aff], np.full(nX, inf)])
        lp.row_lower_ = np.full(nR, -inf)
        lp.row_upper_ = rup
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("simplex_strategy", 4)
        h.passModel(lp)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
        served = -h.getInfo().objective_function_value
        loss = max(0.0, (self.q[aff].sum() - served) / self.Q)
        if want_grad:
            rd = np.asarray(h.getSolution().row_dual[:nD])
            grad[D] = rd * self.Nbase[D] / self.Q
        return loss, grad

    def loss(self, s):
        return self.solve(self.vec(s))[0]

