"""Daily airport capacity states from executed movements (2025).

A movement shortfall counts as unplanned capacity degradation when the airport shows an
abnormal share of departures delayed by more than 60 min (robust z >= Z_STRESS) on the
same day, or when the airport has no measurable departures (closure).
"""
import os
import sys
import numpy as np
import pandas as pd
from common import PROC, MIN_MV, DEADBAND, airports

Z_STRESS = float(os.environ.get("Z_STRESS", 2.0))
CLOSURE_F = 0.9
YEAR = int(os.environ.get("YEAR", 2025))
SUF = "" if YEAR == 2025 else f"_{YEAR}"
FLIGHTS = os.path.join(PROC, f"flights_all{SUF}.parquet")


def movements():
    df = pd.read_parquet(FLIGHTS,
                         columns=["flt", "dep_r", "arr_r", "atd", "ata"])
    ex = df[df.atd.notna()].drop_duplicates(["flt", "atd", "dep_r"])
    cn = set(airports().query("is_china == 1").index)
    d1 = ex[ex.dep_r.isin(cn)].groupby([ex.dep_r.astype(str), ex.atd.dt.normalize()]).size()
    a = ex[ex.ata.notna() & ex.arr_r.isin(cn)]
    d2 = a.groupby([a.arr_r.astype(str), a.ata.dt.normalize()]).size()
    d1.index.names = d2.index.names = ["ap", "day"]
    mv = d1.add(d2, fill_value=0).unstack(0)
    return mv.reindex(pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31")).fillna(0)


def delay_share(cols, index):
    df = pd.read_parquet(FLIGHTS, columns=["flt", "dep_r", "std", "atd"])
    df = df[df.atd.notna() & df["std"].notna()].drop_duplicates(["flt", "atd", "dep_r"])
    dl = (df.atd - df["std"]).dt.total_seconds() / 60
    df = df[(dl > -60) & (dl < 1440)].assign(late=(dl > 60), day=df["std"].dt.normalize())
    df = df[df.dep_r.isin(cols)]
    return df.groupby(["day", df.dep_r.astype(str)], observed=True).late.mean().unstack().reindex(index)


def baseline(P):
    B = P * np.nan
    for k in range(7):
        idx = P.index[P.index.dayofweek == k]
        B.loc[idx] = P.loc[idx].rolling(9, center=True, min_periods=4).median().values
    return B


if __name__ == "__main__":
    P = movements()
    B = baseline(P)
    keep = P.columns[P.mean() >= MIN_MV]
    if YEAR != 2025:
        keep = pd.read_parquet(os.path.join(PROC, "states.parquet")).columns
        P = P.reindex(columns=P.columns.union(keep), fill_value=0)
    R = (P[keep] / B[keep]).where(B[keep] > 0)
    Rn = R.div(R.median(axis=1), axis=0)
    F = (1 - Rn).clip(0, 1).fillna(0)
    F = F.where(F >= DEADBAND, 0.0)
    p60 = delay_share(keep, F.index)
    med = p60.median()
    Z = (p60 - med) / ((p60 - med).abs().median() + 0.01)
    stress = (Z >= Z_STRESS) | (p60.isna() & (F >= CLOSURE_F))
    Fs = F.where(stress.reindex_like(F).fillna(False), 0.0)
    P.to_parquet(os.path.join(PROC, f"movements{SUF}.parquet"))
    B.to_parquet(os.path.join(PROC, f"baseline{SUF}.parquet"))
    F.to_parquet(os.path.join(PROC, f"states_raw{SUF}.parquet"))
    Z.to_parquet(os.path.join(PROC, f"delayz{SUF}.parquet"))
    name = f"states{SUF}.parquet" if len(sys.argv) < 2 else sys.argv[1]
    Fs.to_parquet(os.path.join(PROC, name))
    share = P[keep].sum().sum() / P.sum().sum()
    print(f"monitored airports {len(keep)}, movement share {share:.3f}, z threshold {Z_STRESS}")
    print(f"airport-days f>0 raw {(F > 0).mean().mean():.4f} stressed {(Fs > 0).mean().mean():.4f}; f>=0.5: {(Fs >= 0.5).mean().mean():.5f}")
    print("days with any f>=0.5:", int((Fs >= 0.5).any(axis=1).sum()))

