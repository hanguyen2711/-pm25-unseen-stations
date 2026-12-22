#!/usr/bin/env python3
"""Learned models given the same spatial information as the distance-based baselines (strict LOSO).
For each held-out station s, everything is rebuilt from the remaining stations R:
  base  : network summaries of the other stations + weather + calendar (as in the main runs)
  +sp   : base + hourly IDW, nearest-station and ordinary-kriging estimates from the other stations
  +sp+xy: +sp + station coordinates (latitude, longitude)
  RK    : regression kriging = base model + ordinary kriging of the other stations' residuals at the same hour
Kriging variograms are fitted on the training period of R only (PM2.5 for the kriging input, training residuals
for RK). Training rows get their spatial inputs leave-self-out within R; the target's from R.
Ridge (deterministic), LightGBM and MLP with seeds 42-44 (MLP training cap as in the main runs).
Output: one csv per held-out station (checkpointing); columns "<model>|<variant>|<seed>".
Usage: python spatial_learned.py <net> <out_dir> [models] [seeds]"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("go", HERE / "group_out_lib.py")
GO = importlib.util.module_from_spec(spec); spec.loader.exec_module(GO)
RF, P = GO.RF, GO.P

net, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["Ridge", "LightGBM", "MLP"]
SEEDS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [42, 43, 44]
CAP = 40000 if net in ("Seoul", "Slovenia") else 80000
df, met, split = GO.load(net)
coords = GO.coords_for(net)
stations = sorted(df.station.unique())


def dmat(a, b):
    la1 = np.radians([coords[s][0] for s in a])[:, None]; lo1 = np.radians([coords[s][1] for s in a])[:, None]
    la2 = np.radians([coords[s][0] for s in b])[None, :]; lo2 = np.radians([coords[s][1] for s in b])[None, :]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def expo(h, nug, sill, rng):
    return nug + sill * (1 - np.exp(-h / rng))


def fit_vg(wide_tr, st):
    D = dmat(st, st); V = wide_tr[st].values; h, g = [], []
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


def krige(d_t, D_o, V, vg):
    """Ordinary kriging of one target from source columns V (hours x sources), weights per availability pattern."""
    gam = lambda h: np.where(h > 0, expo(h, *vg), 0.0)
    av = ~np.isnan(V); est = np.full(len(V), np.nan)
    keys = pd.Series([a.tobytes() for a in av])
    for _, idx in keys.groupby(keys).groups.items():
        idx = np.asarray(idx); a = av[idx[0]]
        if not a.any():
            continue
        m = a.sum(); A = np.ones((m + 1, m + 1)); A[:m, :m] = gam(D_o[np.ix_(a, a)]); A[m, m] = 0
        b = np.ones(m + 1); b[:m] = gam(d_t[a])
        try:
            w = np.linalg.solve(A, b)[:m]
        except np.linalg.LinAlgError:
            w = np.full(m, 1 / m)
        est[idx] = V[idx][:, a] @ w
    return est


def spatial_inputs(wide, target, sources, vg):
    """IDW, nearest and kriging estimates at `target` from `sources` (hourly)."""
    V = wide[sources].values; d = dmat([target], sources)[0]; av = ~np.isnan(V)
    w = np.where(av, 1 / d ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        idw = np.where(av.any(1), (np.where(av, V, 0) * w).sum(1) / w.sum(1), np.nan)
    o = np.argsort(d); Vo, Ao = V[:, o], av[:, o]
    nn = np.where(Ao.any(1), Vo[np.arange(len(Vo)), Ao.argmax(1)], np.nan)
    kr = krige(d, dmat(sources, sources), V, vg)
    return pd.DataFrame({"t": wide.index, "station": target, "sp_idw": idw, "sp_nearest": nn, "sp_krig": kr})


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


for s in stations:
    f = out / f"{net}_{s}.csv"
    if f.exists():
        continue
    R = [x for x in stations if x != s]
    dR = df[df.station.isin(R)]
    trR, _ = P.build_t2(dR, met); trR = trR.dropna(subset=["y", "net_mean"])
    allS, feats = P.build_t2(df, met)  # rows of s: summaries from the other stations only
    teS = allS[(allS.station == s) & (allS.t >= split)].dropna(subset=["y", "net_mean"]).copy()
    wide = df.pivot(index="t", columns="station", values="PM2.5")
    vg = fit_vg(wide[wide.index < split], R)
    sp_tr = pd.concat([spatial_inputs(wide, j, [x for x in R if x != j], vg) for j in R])
    sp_te = spatial_inputs(wide, s, R, vg)
    trR = trR.merge(sp_tr, on=["t", "station"], how="left"); teS = teS.merge(sp_te, on=["t", "station"], how="left")
    for X in (trR, teS):
        X["lat"] = X.station.map(lambda z: coords[z][0]); X["lon"] = X.station.map(lambda z: coords[z][1])
    tr = trR[trR.t < split]
    F = {"base": feats, "+sp": feats + ["sp_idw", "sp_nearest", "sp_krig"],
         "+sp+xy": feats + ["sp_idw", "sp_nearest", "sp_krig", "lat", "lon"]}
    y = teS.y.values
    row = {"network": net, "station": s, "n_test": len(teS), "rmse_kriging_input": rmse(y, teS.sp_krig.values),
           "rmse_idw": rmse(y, teS.sp_idw.values), "rmse_median": rmse(y, teS.net_median.values)}
    for m in MODELS:
        for seed in (SEEDS[:1] if m == "Ridge" else SEEDS):
            for v, fs in F.items():
                mod = RF.fit(m, tr, fs, seed, CAP)
                row[f"{m}|{v}|{seed}"] = rmse(y, mod.predict(teS[fs]))
                if v == "base":
                    # regression kriging: krige the remaining stations' residuals (their own features, built from R)
                    resR = trR.assign(res=trR.y - mod.predict(trR[fs]))
                    rw = resR.pivot(index="t", columns="station", values="res").reindex(columns=R)
                    vgr = fit_vg(rw[rw.index < split], R)
                    rk = krige(dmat([s], R)[0], dmat(R, R), rw.reindex(teS.t).values, vgr)
                    row[f"{m}|RK|{seed}"] = rmse(y, mod.predict(teS[fs]) + np.nan_to_num(rk))
    pd.DataFrame([row]).to_csv(f, index=False)
    print(net, s, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, flush=True)
