"""Capacitated US domestic passenger network from BTS T-100 segment data (2025), with the same
path structure as the Chinese network: direct, substitute airport within SUB_KM, one hub connection."""
import os
import glob
import pickle
import zipfile
import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import DATA, PROC, haversine

N_HUBS = 12
SUB_KM = 100.0
MIN_WEEKLY = 1.0


def coords():
    oa = pd.read_csv(os.path.join(DATA, "external", "ourairports.csv"),
                     usecols=["ident", "iata_code", "iso_country", "iso_region", "latitude_deg", "longitude_deg", "type"])
    us = oa[oa.ident.str.match(r"^K[A-Z0-9]{3}$", na=False)].assign(iata_code=lambda x: x.ident.str[1:])
    oa = pd.concat([oa.dropna(subset=["iata_code"]), us])
    oa = oa.sort_values("type").drop_duplicates("iata_code").set_index("iata_code")
    return oa


DIVISIONS = {
    0: "CT ME MA NH RI VT", 1: "NJ NY PA", 2: "IL IN MI OH WI", 3: "IA KS MN MO NE ND SD",
    4: "DE DC FL GA MD NC SC VA WV PR VI", 5: "AL KY MS TN", 6: "AR LA OK TX",
    7: "AZ CO ID MT NV NM UT WY", 8: "AK CA HI OR WA GU"}


def us_groups(cols):
    st = {s: g for g, v in DIVISIONS.items() for s in v.split()}
    reg = coords().reindex(cols).iso_region.fillna("US-XX").str[3:]
    return np.array([st.get(s, 8) for s in reg])


def load_legs():
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, "external", "t100", "*.zip"))):
        z = zipfile.ZipFile(f)
        out.append(pd.read_csv(z.open("T_T100D_SEGMENT_ALL_CARRIER.csv"),
                               usecols=["DEPARTURES_PERFORMED", "SEATS", "PASSENGERS", "ORIGIN", "DEST", "CLASS"]))
    t = pd.concat(out, ignore_index=True)
    t = t[(t.CLASS == "F") & (t.ORIGIN != t.DEST)]
    g = t.groupby(["ORIGIN", "DEST"])[["DEPARTURES_PERFORMED", "SEATS", "PASSENGERS"]].sum().reset_index()
    g.columns = ["src", "dst", "freq", "seats", "pax"]
    g = g[(g.freq > 0) & (g.pax > 0) & (g.seats > 0)]
    g["n"] = g.freq / 365.0
    g["q"] = g.pax / 365.0
    g["cap"] = g.seats / g.freq
    g["layer"] = "dom"
    return g[g.n * 7 >= MIN_WEEKLY].reset_index(drop=True)


def build():
    legs = load_legs()
    oa = coords()
    legs = legs[legs.src.isin(oa.index) & legs.dst.isin(oa.index)].reset_index(drop=True)
    key = {(r.src, r.dst): i for i, r in enumerate(legs.itertuples())}
    deg = pd.concat([legs.src, legs.dst]).value_counts()
    hubs = list(deg.index[:N_HUBS])
    nodes = sorted(set(legs.src) | set(legs.dst))
    lat, lon = oa.latitude_deg.to_dict(), oa.longitude_deg.to_dict()
    subs = {a: [] for a in nodes}
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            if haversine(lat[a], lon[a], lat[b], lon[b]) <= SUB_KM:
                subs[a].append(b)
                subs[b].append(a)
    p_od, p_legs = [], []
    for od, r in enumerate(legs.itertuples()):
        o, d = r.src, r.dst
        p_od.append(od); p_legs.append([od])
        for o2 in [o] + subs[o]:
            for d2 in [d] + subs[d]:
                k = key.get((o2, d2))
                if (o2, d2) != (o, d) and k is not None:
                    p_od.append(od); p_legs.append([k])
        for h in hubs:
            if h in (o, d):
                continue
            k1, k2 = key.get((o, h)), key.get((h, d))
            if k1 is not None and k2 is not None:
                p_od.append(od); p_legs.append([k1, k2])
    net = dict(legs=legs, nodes=nodes, hubs=hubs, subs=subs, p_od=np.array(p_od), p_legs=p_legs, lam=1.0)
    with open(os.path.join(PROC, "network_us.pkl"), "wb") as fh:
        pickle.dump(net, fh)
    pairs = sum(len(v) for v in subs.values()) // 2
    print(f"US legs {len(legs)}, paths {len(p_od)}, nodes {len(nodes)}, hubs {hubs}, substitute pairs {pairs}")


if __name__ == "__main__":
    build()
