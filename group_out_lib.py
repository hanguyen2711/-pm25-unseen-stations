"""Shared loaders for the strict follow-up analyses (same data and cleaning as the main study)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("AIR_DATA", HERE.parent))  # data folder, see README
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4
SST = os.environ.get("SEOUL_STATIONS", str(ROOT / "seoul2/Measurement_station_info.csv"))


def load(net):
    if net == "Beijing":
        df, pol, met, split = P.load_beijing(ROOT / "bj/inner/PRSA_Data_20130301-20170228")
        return RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + [m for m in met if m != "rain"])[0], met, split
    if net == "Seoul":
        df, pol, met, split = P4.load_seoul_raw(ROOT / "seoul2/Measurement_info.csv", SST, clean=True)
        return P.regularize(df), met, split
    if net == "Delhi":
        df, pol, met, split = P4.load_delhi(ROOT / "delhi/bzhzr9b64v-1")
        return RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)[0], met, split
    if net == "HCMC":
        df, pol, met, split = P.load_hcmc(ROOT / "hcm/The HelthyAir Dataset Outdoor Air Quality in Ho Chi Minh City, Vietnam/Air Quality Ho Chi Minh City.csv")
        return RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)[0], met, split
    if net == "Slovenia":
        df, pol, met, split = P4.load_slovenia(ROOT / "slo")
        return RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + [m for m in met if m != "rain"])[0], met, split
    df = pd.read_csv(ROOT / f"india/sel/city_{net}.csv", parse_dates=["t"])
    return P.regularize(df), [], pd.Timestamp("2019-07-01")


def coords_for(net):
    return RF.load_coords(str(ROOT / "meta/stations.csv"), SST).get(net)


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))
