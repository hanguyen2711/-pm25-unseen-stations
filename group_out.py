#!/usr/bin/env python3
"""Leave-group-out evaluation and ordinary kriging.

For each network, hide a group of stations (one station = leave-one-out, or a random 20% / 50% of stations,
10 random groups each). Everything that is used to estimate the hidden stations comes from the REMAINING
stations only: the training rows of the learned models (Ridge, LightGBM seed 42), the network aggregates that
are their inputs, and the no-training baselines NetworkMean, NetworkMedian, IDW and ordinary kriging (OK).
OK uses, for each hour, the stations with a reading and an exponential variogram (nugget, sill, range) fitted
once to the training period of the remaining stations (semivariance of each station pair against distance).
The penalty of a learned model is RMSE at the hidden station / RMSE of the same model trained on all
stations (seen) - 1, averaged over the station's hidden repeats and then over stations.
Usage: python group_out.py <net> <out_dir> [repeats]   (data paths are those of the main study)"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4
ROOT = Path(os.environ.get("AIR_DATA", HERE.parent))  # data folder, see README
net, out = sys.argv[1], Path(sys.argv[2])
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out.mkdir(parents=True, exist_ok=True)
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


df, met, split = load(net)
coords = RF.load_coords(str(ROOT / "meta/stations.csv"), SST).get(net)
stations = sorted(df.station.unique())
n = len(stations)


def dist_matrix(st):
    lat = np.radians([coords[s][0] for s in st]); lon = np.radians([coords[s][1] for s in st])
    a = np.sin((lat[:, None] - lat[None, :]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def expo(h, nug, sill, rng):
    return nug + sill * (1 - np.exp(-h / rng))


def fit_variogram(wide_tr, st):
    D = dist_matrix(st)
    h, g = [], []
    V = wide_tr[st].values
    for i in range(len(st)):
        for j in range(i + 1, len(st)):
            ok = ~np.isnan(V[:, i]) & ~np.isnan(V[:, j])
            if ok.sum() > 100:
                h.append(D[i, j]); g.append(0.5 * np.mean((V[ok, i] - V[ok, j]) ** 2))
    h, g = np.array(h), np.array(g)
    try:
        p, _ = curve_fit(expo, h, g, p0=[g.min() * 0.5, g.max(), max(h.mean(), 1.0)],
                         bounds=([0, 0, 0.1], [np.inf, np.inf, 1e4]), maxfev=20000)
    except Exception:
        p = np.array([0.0, g.mean(), h.mean()])
    return p


def kriging(target_xy_d, D_obs, values, avail, vg):
    """Ordinary kriging of one target for all hours; one weight vector per availability pattern."""
    nug, sill, rng = vg
    gam = lambda h: np.where(h > 0, expo(h, nug, sill, rng), 0.0)
    est = np.full(values.shape[0], np.nan)
    pats = pd.Series([a.tobytes() for a in avail])
    for key, idx in pats.groupby(pats).groups.items():
        a = avail[idx[0]]
        if not a.any():
            continue
        m = a.sum()
        A = np.ones((m + 1, m + 1)); A[:m, :m] = gam(D_obs[np.ix_(a, a)]); A[m, m] = 0.0
        b = np.ones(m + 1); b[:m] = gam(target_xy_d[a])
        try:
            w = np.linalg.solve(A, b)[:m]
        except np.linalg.LinAlgError:
            w = np.full(m, 1.0 / m)
        est[idx] = values[np.asarray(idx)][:, a] @ w
    return est


def features(d):
    x, feats = P.build_t2(d, met)
    return x.dropna(subset=["y", "net_mean"]), feats


# seen models: trained on all stations (reference for the penalty)
full, feats = features(df)
tr_full = full[full.t < split]
SEEDS = [42, 43, 44]
te_full = full[full.t >= split]
seen_rmse = {}
for m in ["Ridge", "LightGBM"]:
    per = []
    for sd in (SEEDS if m == "LightGBM" else [42]):
        p = RF.fit(m, tr_full, feats, sd, 80000).predict(te_full[feats])
        e = pd.DataFrame({"station": te_full.station.values, "se": (te_full.y.values - p) ** 2})
        per.append(np.sqrt(e.groupby("station").se.mean()))
    seen_rmse[m] = pd.concat(per, axis=1).mean(axis=1)

wide_all = df.pivot(index="t", columns="station", values="PM2.5")[stations]
rng = np.random.default_rng(7)
designs = [("loso", [[s] for s in stations])]
for frac in (0.2, 0.5):
    k = max(1, int(round(frac * n)))
    designs.append((f"{int(frac * 100)}%", [sorted(rng.choice(stations, size=k, replace=False)) for _ in range(REPS)]))
if coords:
    from sklearn.cluster import KMeans
    K = 3 if n <= 6 else (4 if n <= 12 else 5)
    xy = np.array([coords[s] for s in stations])
    lab = KMeans(n_clusters=K, n_init=20, random_state=0).fit_predict(xy)
    designs.append(("cluster", [[s for s, l in zip(stations, lab) if l == c] for c in range(K)]))

rows = []
for design, groups in designs:
    for gi, G in enumerate(groups):
        rest = [s for s in stations if s not in G]
        d_rest = df[df.station.isin(rest)]
        tr, _ = features(d_rest)
        tr = tr[tr.t < split]
        mods = {"Ridge": [RF.fit("Ridge", tr, feats, 42, 80000)],
                "LightGBM": [RF.fit("LightGBM", tr, feats, sd, 80000) for sd in SEEDS]}
        if coords:
            Dr = dist_matrix(rest)
            vg = fit_variogram(wide_all[wide_all.index < split], rest)
        for g in G:
            x, _ = features(df[df.station.isin(rest + [g])])
            te = x[(x.station == g) & (x.t >= split)]
            if te.empty:
                continue
            y = te.y.values
            r = {"network": net, "design": design, "group": gi, "group_size": len(G), "station": g, "n": len(y),
                 "rmse_networkmean": np.sqrt(np.mean((y - te.net_mean.values) ** 2)),
                 "rmse_networkmedian": np.sqrt(np.mean((y - te.net_median.values) ** 2))}
            for m, ms in mods.items():
                r[f"rmse_{m}"] = float(np.mean([np.sqrt(np.mean((y - mod.predict(te[feats])) ** 2)) for mod in ms]))
                r[f"seen_{m}"] = seen_rmse[m].get(g, np.nan)
            if coords:
                W = wide_all.loc[te.t.values, rest].values
                av = ~np.isnan(W)
                dg = dist_matrix(rest + [g])[-1, :-1]
                w = np.where(av, 1 / dg ** 2, 0.0)
                idw = (np.where(av, W, 0.0) * w).sum(1) / w.sum(1)
                ok_ = av.any(1)
                r["rmse_idw"] = np.sqrt(np.mean((y[ok_] - idw[ok_]) ** 2))
                kr = kriging(dg, Dr, W, av, vg)
                okk = ~np.isnan(kr)
                r["rmse_kriging"] = np.sqrt(np.mean((y[okk] - kr[okk]) ** 2))
                r["vg_nugget"], r["vg_sill"], r["vg_range_km"] = vg
            rows.append(r)
        print(net, design, gi, flush=True)
R = pd.DataFrame(rows)
R.to_csv(out / f"group_out_{net}.csv", index=False)
print("done", net)
