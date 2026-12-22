#!/usr/bin/env python3
"""Apply the fixed India selection rules (PROTOCOL.md); write the cleaned hourly data per selected city,
their heterogeneity and station counts, and the pre-registered predictions.
Usage: python india_select.py <station_hour.csv> <stations.csv> <results_full5_dir> <out_dir>"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)

hour_csv, st_csv, res5, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
T0, SPLIT, T1 = pd.Timestamp("2018-01-01"), pd.Timestamp("2019-07-01"), pd.Timestamp("2020-01-01")

h = pd.read_csv(hour_csv, usecols=["StationId", "Datetime", "PM2.5"])
h["t"] = pd.to_datetime(h["Datetime"])
h = h[(h.t >= T0) & (h.t < T1)]
st = pd.read_csv(st_csv)[["StationId", "City"]]
h = h.merge(st, on="StationId")
h = h[h.City != "Delhi"].rename(columns={"StationId": "station"})
h.loc[h["PM2.5"] < 0, "PM2.5"] = np.nan
h = RF.P.regularize(h[["station", "t", "PM2.5", "City"]].drop_duplicates(["station", "t"]))
h, masked = RF.mask_stuck(h, ["PM2.5"], L=24)

n_tr = len(pd.date_range(T0, SPLIT, freq="h", inclusive="left"))
n_te = len(pd.date_range(SPLIT, T1, freq="h", inclusive="left"))
cov = h.assign(tr=h.t < SPLIT).groupby(["City", "station", "tr"])["PM2.5"].count().unstack()
cov = cov.rename(columns={True: "train_hours", False: "test_hours"})
cov["train_cov"], cov["test_cov"] = cov.train_hours / n_tr, cov.test_hours / n_te
cov["included"] = (cov.train_cov >= 0.6) & (cov.test_cov >= 0.6)
cov.reset_index().to_csv(out / "station_coverage.csv", index=False)
per_city = cov.groupby("City").included.sum()
cities = sorted(per_city[per_city >= 5].index)
print("stations passing per city (>=1):", per_city[per_city > 0].to_dict())
print("selected cities:", cities)

# heterogeneity of selected cities (same definition as the main study) and data files
rows = []
for c in cities:
    keep = cov.loc[c][cov.loc[c].included].index
    d = h[(h.City == c) & h.station.isin(keep)][["station", "t", "PM2.5"]]
    d.to_csv(out / f"city_{c.replace(' ', '_')}.csv", index=False)
    het = RF.P4.heterogeneity(d)
    rows.append({"network": c, "stations": len(keep), **het})
H = pd.DataFrame(rows)

# pre-registered predictions
S = pd.read_csv(res5 / "summary_full.csv")
R = S[S.model == "Ridge"].set_index("tag")
info = json.loads((res5 / "network_info_full.json").read_text())
orig = ["Seoul", "Beijing", "Delhi", "HCMC"]
five = orig + ["Slovenia"]
x1 = np.array([info[t]["cv_station_means"] for t in orig]); y1 = R.loc[orig, "gap_mean_pct"].values
b1, a1 = np.polyfit(x1, y1, 1)
x2 = np.log([info[t]["stations"] for t in five]); y2 = R.loc[five, "gap_mean_pct"].values
b2, a2 = np.polyfit(x2, y2, 1)
H["pred_H1_ridge_gap_pct"] = a1 + b1 * H.cv_station_means
H["pred_H2_ridge_gap_pct"] = a2 + b2 * np.log(H.stations)
H["H1_fit"] = f"gap = {a1:.2f} + {b1:.2f}*CV (4 original networks)"
H["H2_fit"] = f"gap = {a2:.2f} + {b2:.2f}*ln(stations) (5 networks)"
H["H3"] = "no learned model clearly better than NetworkMean"
H.to_csv(out / "predictions.csv", index=False)
pd.set_option("display.width", 250)
print(H.drop(columns=["H1_fit", "H2_fit", "H3"]).round(3).to_string(index=False))
print(H.H1_fit.iloc[0]); print(H.H2_fit.iloc[0])
