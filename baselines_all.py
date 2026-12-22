#!/usr/bin/env python3
"""No-training baselines on all networks, test period, same cleaning as the main runs:
NetworkMean, NetworkMedian, Nearest and IDW (the last two only where coordinates exist).
Usage: python baselines_all.py <beijing> <hcmc_csv> <delhi> <seoul_info> <seoul_stations> <slovenia> <india_sel>
                               <meta_csv> <meta_india_csv> <out_dir>"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4
bj, hc, dl, s_info, s_st, sl, ind, meta, meta_in, out = sys.argv[1:11]
out = Path(out); out.mkdir(parents=True, exist_ok=True)

C = RF.load_coords(meta, s_st)
mi = pd.read_csv(meta_in)
for c, g in mi.groupby("city"):
    C[c] = dict(zip(g.station_id, zip(g.latitude, g.longitude)))


def nets():
    df, pol, met, split = P.load_beijing(bj)
    yield "Beijing", RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + [m for m in met if m != "rain"])[0], split
    df, pol, met, split = P4.load_seoul_raw(s_info, s_st, clean=True)
    yield "Seoul", P.regularize(df), split
    df, pol, met, split = P4.load_delhi(dl)
    yield "Delhi", RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)[0], split
    df, pol, met, split = P.load_hcmc(hc)
    yield "HCMC", RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)[0], split
    df, pol, met, split = P4.load_slovenia(sl)
    yield "Slovenia", RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + [m for m in met if m != "rain"])[0], split
    for c in ["Bengaluru", "Hyderabad"]:
        df = pd.read_csv(Path(ind) / f"city_{c}.csv", parse_dates=["t"])
        yield c, P.regularize(df), pd.Timestamp("2019-07-01")


rows = []
for net, df, split in nets():
    wide = df[df.t >= split].pivot(index="t", columns="station", values="PM2.5")
    st = list(wide.columns); V = wide.values
    xy = C.get(net)
    if xy:
        lat = np.radians([xy[s][0] for s in st]); lon = np.radians([xy[s][1] for s in st])
        a = np.sin((lat[:, None] - lat[None, :]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
        D = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    for i, s in enumerate(st):
        oth = [j for j in range(len(st)) if j != i]
        y, X = V[:, i], V[:, oth]
        av = ~np.isnan(X); ok = ~np.isnan(y) & av.any(axis=1)
        y, X, av = y[ok], X[ok], av[ok]
        r = {"network": net, "station": s, "n": int(ok.sum()),
             "rmse_networkmean": float(np.sqrt(np.mean((y - np.nanmean(X, 1)) ** 2))),
             "rmse_networkmedian": float(np.sqrt(np.mean((y - np.nanmedian(X, 1)) ** 2)))}
        if xy:
            d = D[i, oth]; w = np.where(av, 1 / d ** 2, 0.0)
            idw = (np.where(av, X, 0.0) * w).sum(1) / w.sum(1)
            o = np.argsort(d); Xo, Ao = X[:, o], av[:, o]
            nn = Xo[np.arange(len(Xo)), Ao.argmax(1)]
            r.update(rmse_idw=float(np.sqrt(np.mean((y - idw) ** 2))), rmse_nearest=float(np.sqrt(np.mean((y - nn) ** 2))),
                     nearest_km=float(d.min()))
        rows.append(r)
    print(net, flush=True)
R = pd.DataFrame(rows); R.to_csv(out / "baselines_all_per_station.csv", index=False)
print(R.groupby("network")[["rmse_networkmean", "rmse_networkmedian", "rmse_nearest", "rmse_idw"]].mean().round(2))
