"""Daily airport capacity states for the US domestic network (BTS on-time performance data),
using the same definition as the Chinese network."""
import os
import glob
import zipfile
import numpy as np
import pandas as pd
from common import DATA, PROC, MIN_MV, DEADBAND

BTS = os.path.join(DATA, "external", "bts")
Z_STRESS = float(os.environ.get("Z_STRESS", 2.0))
CLOSURE_F = 0.9
COLS = ["FlightDate", "Origin", "Dest", "Cancelled", "CancellationCode", "Diverted", "DepDelay"]


def read_year(year):
    out = []
    for f in sorted(glob.glob(os.path.join(BTS, f"bts_on_time_{year}_*.zip"))):
        z = zipfile.ZipFile(f)
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        out.append(pd.read_csv(z.open(name), usecols=COLS, dtype={"CancellationCode": str}, low_memory=False))
    df = pd.concat(out, ignore_index=True)
    df["day"] = pd.to_datetime(df.FlightDate)
    return df


def baseline(P):
    B = P * np.nan
    for k in range(7):
        idx = P.index[P.index.dayofweek == k]
        B.loc[idx] = P.loc[idx].rolling(9, center=True, min_periods=4).median().values
    return B


def states(year, keep=None):
    df = read_year(year)
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    op = df[df.Cancelled == 0]
    dep = op.groupby(["day", "Origin"]).size()
    arr = op[op.Diverted == 0].groupby(["day", "Dest"]).size()
    dep.index.names = arr.index.names = ["day", "ap"]
    P = dep.add(arr, fill_value=0).unstack().reindex(days).fillna(0)
    if keep is None:
        keep = P.columns[P.mean() >= MIN_MV]
    P = P.reindex(columns=keep, fill_value=0)
    B = baseline(P)
    R = (P / B).where(B > 0)
    Rn = R.div(R.median(axis=1), axis=0)
    F = (1 - Rn).clip(0, 1).fillna(0)
    F = F.where(F >= DEADBAND, 0.0)
    late = op.assign(late=op.DepDelay > 60).groupby(["day", "Origin"]).late.mean().unstack().reindex(index=days, columns=keep)
    med = late.median()
    Z = (late - med) / ((late - med).abs().median() + 0.01)
    stress = (Z >= Z_STRESS) | (late.isna() & (F >= CLOSURE_F))
    Fs = F.where(stress.fillna(False), 0.0)
    canc = df[df.Cancelled == 1].groupby(["day", "Origin", "CancellationCode"]).size().unstack(fill_value=0)
    canc.to_parquet(os.path.join(PROC, f"us_cancel_{year}.parquet"))
    Fs.to_parquet(os.path.join(PROC, f"us_states_{year}.parquet"))
    print(year, f"airports {len(keep)}, airport-days f>0 {(Fs > 0).mean().mean():.4f}, "
          f"days any f>=0.5 {int((Fs >= 0.5).any(axis=1).sum())}", flush=True)
    return keep


if __name__ == "__main__":
    keep = states(2025)
    states(2024, keep)
