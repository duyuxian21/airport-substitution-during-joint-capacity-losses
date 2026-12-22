"""Build the capacitated three-layer flow network and its path set."""
import os
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import OLD, PROC, airports, haversine

LF_CARGO = 0.80
LAMBDA_CARGO = float(os.environ.get("LAMBDA_CARGO", 10.0))
N_HUBS = int(os.environ.get("N_HUBS", 12))
SUB_KM = float(os.environ.get("SUB_KM", 100.0))
MIN_WEEKLY = 1.0


def load_legs():
    base = OLD
    out = []
    for layer in ["dom", "int", "cargo"]:
        e = pd.read_csv(os.path.join(base, f"edges_{layer}.csv"))
        e["layer"] = layer
        out.append(e)
    e = pd.concat(out, ignore_index=True)
    e = e[(e.src != e.dst) & (e.freq > 0)].reset_index(drop=True)
    e["n"] = e.freq / 365.0
    pax = e.layer != "cargo"
    e["q"] = np.where(pax, e.flow / 365.0, LAMBDA_CARGO * e.flow / 365.0)
    e["cap"] = np.where(pax, e.seats_sum / e.freq, LAMBDA_CARGO * (e.flow / e.freq) / LF_CARGO)
    e = e[(e.q > 0) & (e.n * 7 >= MIN_WEEKLY)].reset_index(drop=True)
    return e


def build():
    ap = airports()
    legs = load_legs()
    key = {(r.src, r.dst, r.layer): i for i, r in enumerate(legs.itertuples())}
    cn = set(ap.query("is_china == 1").index)
    dom = legs[legs.layer == "dom"]
    deg = pd.concat([dom.src, dom.dst]).value_counts()
    hubs = [h for h in deg.index if h in cn][:N_HUBS]
    lat, lon = ap.lat.to_dict(), ap.lon.to_dict()
    nodes = sorted(set(legs.src) | set(legs.dst))
    subs = {a: [] for a in nodes}
    cnn = [a for a in nodes if a in cn]
    for i, a in enumerate(cnn):
        for b in cnn[i + 1:]:
            if haversine(lat[a], lon[a], lat[b], lon[b]) <= SUB_KM:
                subs[a].append(b)
                subs[b].append(a)

    paths, p_od, p_legs = [], [], []

    def add(od, lst):
        p_od.append(od)
        p_legs.append(lst)

    for od, r in enumerate(legs.itertuples()):
        o, d, L = r.src, r.dst, r.layer
        add(od, [od])
        for o2 in [o] + subs[o]:
            for d2 in [d] + subs[d]:
                if (o2, d2) == (o, d):
                    continue
                k = key.get((o2, d2, L))
                if k is not None:
                    add(od, [k])
        for h in hubs:
            if h in (o, d):
                continue
            if L == "dom":
                combos = [("dom", "dom")]
            elif L == "int":
                combos = [("dom", "int"), ("int", "dom"), ("int", "int")]
            else:
                combos = [("cargo", "cargo")]
            for l1, l2 in combos:
                k1, k2 = key.get((o, h, l1)), key.get((h, d, l2))
                if k1 is not None and k2 is not None:
                    add(od, [k1, k2])
    nP, nE = len(p_od), len(legs)
    rows, cols = [], []
    for p, lst in enumerate(p_legs):
        for k in lst:
            rows.append(k)
            cols.append(p)
    A_leg = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nE, nP))
    A_dem = sp.csr_matrix((np.ones(nP), (np.array(p_od), np.arange(nP))), shape=(nE, nP))
    nid = {a: i for i, a in enumerate(nodes)}
    r2 = np.concatenate([legs.src.map(nid).values, legs.dst.map(nid).values])
    c2 = np.concatenate([np.arange(nE), np.arange(nE)])
    A_node = sp.csr_matrix((np.ones(2 * nE), (r2, c2)), shape=(len(nodes), nE))
    net = dict(legs=legs, nodes=nodes, hubs=hubs, subs=subs, p_od=np.array(p_od), p_legs=p_legs,
               A_leg=A_leg, A_dem=A_dem, A_node=A_node, lam=LAMBDA_CARGO)
    with open(os.path.join(PROC, os.environ.get("NETWORK", "network.pkl")), "wb") as fh:
        pickle.dump(net, fh)
    pairs = sorted({tuple(sorted((a, b))) for a in subs for b in subs[a]})
    print(f"legs {nE}, paths {nP}, nodes {len(nodes)}, hubs {len(hubs)}, substitute pairs {len(pairs)}")
    print(pairs)
    return net


if __name__ == "__main__":
    build()
