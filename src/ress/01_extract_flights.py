"""Extract a compact flight table from the monthly CAAC flight operation records (restricted)."""
import os
import sys
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

YEAR = int(os.environ.get("YEAR", 2025))
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "restricted", f"flights_{YEAR}")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "processed")

COLS = ["MISSION_TYPE", "MISSION_SEQ", "MISSION_DATE", "STATUS", "FLIGHTID", "AIRLINE",
        "S_GJ", "S_TASK", "P_TASK", "S_DEPAP", "S_DEPTIME", "S_ARRAP", "S_ARRTIME",
        "P_DEPAP", "P_DEPTIME", "P_ARRAP", "P_ARRTIME", "P_AIRCRAFTTYPE", "S_AIRCRAFTTYPE",
        "P_REGISTENUM", "R_DEPAP", "R_DEPTIME", "R_ARRAP", "R_ARRTIME", "R_OUTTIME", "R_INNTIME"]


def to_ts(s):
    return pd.to_datetime(s.str.slice(0, 12), format="%Y%m%d%H%M", errors="coerce")


def one_month(m):
    f = os.path.join(RAW, f"fme{YEAR}{m:02d}.csv")
    with open(f, "rb") as fh:
        head = fh.read(200000)
    try:
        head.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        enc = "gb18030"
    df = pd.read_csv(f, encoding=enc, encoding_errors="replace", usecols=COLS, dtype=str)
    df = df[df.MISSION_TYPE.isin(["1", "2", "4", "5", "6"])]
    out = pd.DataFrame({
        "date": pd.to_datetime(df.MISSION_DATE, format="%Y%m%d", errors="coerce"),
        "mtype": df.MISSION_TYPE.astype("int8"),
        "seq": df.MISSION_SEQ,
        "status": df.STATUS,
        "flt": df.FLIGHTID,
        "airline": df.AIRLINE,
        "pc": df.S_GJ.map({"客运": "P", "货运": "C"}),
        "task": df.P_TASK.fillna(df.S_TASK.str.slice(0, 1)),
        "dep_s": df.P_DEPAP.fillna(df.S_DEPAP),
        "arr_s": df.P_ARRAP.fillna(df.S_ARRAP),
        "std": to_ts(df.P_DEPTIME.fillna(df.S_DEPTIME)),
        "sta": to_ts(df.P_ARRTIME.fillna(df.S_ARRTIME)),
        "actype": df.P_AIRCRAFTTYPE.fillna(df.S_AIRCRAFTTYPE.str.split("/").str[0]),
        "reg": df.P_REGISTENUM,
        "dep_r": df.R_DEPAP,
        "arr_r": df.R_ARRAP,
        "atd": to_ts(df.R_DEPTIME),
        "ata": to_ts(df.R_ARRTIME),
        "aobt": to_ts(df.R_OUTTIME),
        "aibt": to_ts(df.R_INNTIME),
    })
    out = out.drop_duplicates(["flt", "date", "dep_s", "seq"])
    return out


if __name__ == "__main__":
    months = range(1, 13) if len(sys.argv) < 2 else [int(x) for x in sys.argv[1:]]
    workers = max(1, min(len(months), (os.cpu_count() or 2) // 2, 6))
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(one_month, months))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["flt", "date", "dep_s", "seq"])
    df = df[(df.date >= f"{YEAR}-01-01") & (df.date <= f"{YEAR}-12-31")]
    for c in ["status", "airline", "pc", "task", "dep_s", "arr_s", "dep_r", "arr_r", "actype", "seq"]:
        df[c] = df[c].astype("category")
    tag = "all" if len(months) == 12 else "m" + "_".join(map(str, months))
    if YEAR != 2025:
        tag += f"_{YEAR}"
    df.to_parquet(os.path.join(OUT, f"flights_{tag}.parquet"), index=False)
    print(len(df), df.date.min(), df.date.max())


