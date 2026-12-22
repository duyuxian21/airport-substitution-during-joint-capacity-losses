import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
PROC = os.path.join(DATA, "processed")
OLD = os.path.join(DATA, "restricted")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
for _d in (PROC, RES, FIG):
    os.makedirs(_d, exist_ok=True)

DEADBAND = 0.10
MIN_MV = 20.0


def airports():
    ap = pd.read_csv(os.path.join(OLD, "airports_cn.csv"))
    ap = ap.set_index("code")
    oa_path = os.path.join(DATA, "external", "ourairports.csv")
    if os.path.exists(oa_path):
        oa = pd.read_csv(oa_path, usecols=["ident", "gps_code", "icao_code", "latitude_deg", "longitude_deg"])
        for col in ["icao_code", "gps_code", "ident"]:
            ref = oa.dropna(subset=[col]).drop_duplicates(col).set_index(col)
            miss = ap.index[ap.lat.isna() & ap.index.isin(ref.index)]
            ap.loc[miss, "lat"] = ref.loc[miss, "latitude_deg"].values
            ap.loc[miss, "lon"] = ref.loc[miss, "longitude_deg"].values
    return ap


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def load_states(year=None):
    year = str(year or os.environ.get("YEAR", "2025"))
    if os.environ.get("STATES"):
        return pd.read_parquet(os.path.join(PROC, os.environ["STATES"]))
    if os.environ.get("REGION", "cn") == "us":
        return pd.read_parquet(os.path.join(PROC, f"us_states_{year}.parquet"))
    return pd.read_parquet(os.path.join(PROC, "states.parquet" if year == "2025" else f"states_{year}.parquet"))
