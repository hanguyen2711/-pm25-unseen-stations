#!/usr/bin/env python3
"""
Full experiment: PM2.5 virtual sensors at seen vs unseen stations on four monitoring networks.

Networks : Beijing (12), Seoul (25), Delhi (6), HCMC (6)
Task     : estimate PM2.5 at station s, hour t, with no pollutant reading from s.
           Features: weather at s (when available), calendar, other stations' PM2.5 at t
           (mean, median, min, max, std, count).
Settings : seen   = trained on the training period of all stations (incl. s)
           unseen = trained on the training period of all stations except s
Split    : chronological. The last 15% of the training period is an early-stopping block
           (LightGBM, MLP); the test period is never used for any choice.
Models   : NetworkMean (no training), Ridge, LightGBM, MLP; LightGBM/MLP over several seeds.
Cleaning : flagged values (instrument status for Seoul; frozen runs >= 24 h elsewhere) -> missing.
           A 'raw' variant keeps them for the data-quality sensitivity analysis.
Outputs  : per-station metrics (overall, high-pollution hours, season), predictions for SHAP.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = _load("pilot")
P4 = _load("pilot4")

HIGH = {"Beijing": 75.0, "Seoul": 35.0, "Delhi": 75.0, "HCMC": 50.0}   # national 24-h style thresholds


def mask_stuck(df, cols, L=24):
    df = df.sort_values(["station", "t"]).copy()
    n_masked = {}
    for c in cols:
        tot = 0
        for s, idx in df.groupby("station").groups.items():
            # runs are counted over consecutive *observed* values, so a frozen sensor whose
            # output is interrupted by missing hours is still caught
            x = df.loc[idx, c].round(1).dropna()
            grp = (x != x.shift()).cumsum()
            run = x.groupby(grp).transform("size")
            bad = x.index[(run >= L).values]
            tot += len(bad)
            df.loc[bad, c] = np.nan
        n_masked[c] = tot
    return df, n_masked


def season(t, city):
    m = t.dt.month
    if city == "HCMC":   # tropical: dry Dec-Apr, wet May-Nov
        return np.where(m.isin([12, 1, 2, 3, 4]), "dry", "wet")
    if city == "Delhi":  # winter Nov-Feb is the pollution season
        return np.select([m.isin([11, 12, 1, 2]), m.isin([3, 4, 5, 6]), m.isin([7, 8, 9, 10])],
                         ["winter", "pre-monsoon", "monsoon"], "other")
    return np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
                     ["winter", "spring", "summer"], "autumn")


def make_model(name, seed):
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "MLP":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512,
                                          learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=5,
                                          random_state=seed))
    raise ValueError(name)


def fit_lgb(tr, feats, seed, val_frac=0.15):
    """Early stopping on the chronologically last part of the training period."""
    cut = tr["t"].quantile(1 - val_frac)
    a, b = tr[tr["t"] < cut], tr[tr["t"] >= cut]
    m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=seed, verbose=-1, n_jobs=2)
    m.fit(a[feats], a["y"], eval_set=[(b[feats], b["y"])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def fit(name, tr, feats, seed, mlp_cap):
    if name == "LightGBM":
        return fit_lgb(tr, feats, seed)
    if name == "MLP" and len(tr) > mlp_cap:
        tr = tr.sample(mlp_cap, random_state=seed).sort_values("t")
    return make_model(name, seed).fit(tr[feats], tr["y"])


def metrics(y, p, hi, seas):
    e = p - y
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
           "bias": float(np.mean(e))}
    m = y > hi
    out["n_high"] = int(m.sum())
    out["mae_high"] = float(np.mean(np.abs(e[m]))) if m.any() else np.nan
    out["bias_high"] = float(np.mean(e[m])) if m.any() else np.nan
    for s in np.unique(seas):
        k = seas == s
        out[f"rmse_{s}"] = float(np.sqrt(np.mean(e[k] ** 2)))
    return out


def run_network(city, df, met, split, seeds, models, mlp_cap, tag, pred_dir):
    d, feats = P.build_t2(df, met)
    d = d.dropna(subset=["y", "net_mean"]).copy()
    d["season"] = season(d["t"], city)
    tr_all, te_all = d[d["t"] < split], d[d["t"] >= split]
    hi = HIGH[city]
    rows, preds = [], []
    stations = sorted(d["station"].unique())
    for seed in seeds:
        seen = {m: fit(m, tr_all, feats, seed, mlp_cap) for m in models
                if not (m == "Ridge" and seed != seeds[0])}
        for s in stations:
            te = te_all[te_all["station"] == s]
            if te.empty:
                continue
            tr = tr_all[tr_all["station"] != s]
            y, seas = te["y"].values, te["season"].values
            if seed == seeds[0]:
                p = te["net_mean"].values
                rows.append({"tag": tag, "city": city, "station": s, "model": "NetworkMean", "setting": "no-training",
                             "seed": -1, **metrics(y, p, hi, seas)})
            for m in seen:
                p_seen = seen[m].predict(te[feats])
                p_un = fit(m, tr, feats, seed, mlp_cap).predict(te[feats])
                for setting, p in [("seen", p_seen), ("unseen", p_un)]:
                    rows.append({"tag": tag, "city": city, "station": s, "model": m, "setting": setting,
                                 "seed": seed if m != "Ridge" else -1, **metrics(y, p, hi, seas)})
                if seed == seeds[0] and m == "LightGBM":
                    preds.append(pd.DataFrame({"tag": tag, "city": city, "station": s, "t": te["t"].values, "y": y,
                                               "p_seen": p_seen, "p_unseen": p_un, "net_mean": te["net_mean"].values}))
        print(f"  {tag} seed {seed} done", flush=True)
    if preds:
        pd.concat(preds).to_parquet(pred_dir / f"pred_{tag}.parquet", index=False)
    return rows, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beijing", required=True)
    ap.add_argument("--hcmc", required=True)
    ap.add_argument("--delhi", required=True)
    ap.add_argument("--seoul-info", required=True)
    ap.add_argument("--seoul-stations", required=True)
    ap.add_argument("--out", default="results_full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=["Ridge", "LightGBM", "MLP"])
    ap.add_argument("--mlp-cap", type=int, default=80000)
    ap.add_argument("--only", nargs="*", default=None, help="subset of tags to run")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def nets():
        df, pol, met, split = P.load_beijing(a.beijing)
        df = P.regularize(df)
        yield "Beijing", "Beijing", df, pol, met, split, True
        df, pol, met, split = P4.load_seoul_raw(a.seoul_info, a.seoul_stations, clean=True)
        yield "Seoul", "Seoul", P.regularize(df), pol, met, split, False
        df, pol, met, split = P4.load_seoul_raw(a.seoul_info, a.seoul_stations, clean=False)
        yield "Seoul", "Seoul_raw", P.regularize(df), pol, met, split, False
        df, pol, met, split = P4.load_delhi(a.delhi)
        df = P.regularize(df)
        yield "Delhi", "Delhi", df, pol, met, split, True
        yield "Delhi", "Delhi_raw", df, pol, met, split, False
        df, pol, met, split = P.load_hcmc(a.hcmc)
        df = P.regularize(df)
        yield "HCMC", "HCMC", df, pol, met, split, True
        yield "HCMC", "HCMC_raw", df, pol, met, split, False
        # COVID sensitivity: drop HCMC strict social-distancing period from training
        lock = (df["t"] >= "2021-07-09") & (df["t"] < "2021-10-01")
        yield "HCMC", "HCMC_noLockdown", df[~lock].copy(), pol, met, split, True

    all_rows, info = [], {}
    for city, tag, df, pol, met, split, clean in nets():
        if a.only and tag not in a.only:
            continue
        t0 = time.time()
        masked = {}
        if clean and met + pol:
            df, masked = mask_stuck(df, ["PM2.5"] + pol + [m for m in met if m not in ("rain",)])
        het = P4.heterogeneity(df)
        info[tag] = {"city": city, "stations": int(df["station"].nunique()), "start": str(df["t"].min()),
                     "end": str(df["t"].max()), "split": str(split), "masked_values": masked, **het}
        rows, feats = run_network(city, df, met, split, a.seeds, a.models, a.mlp_cap, tag, out)
        info[tag]["features"] = feats
        all_rows += rows
        pd.DataFrame(all_rows).to_csv(out / "per_station_full.csv", index=False)
        (out / "network_info_full.json").write_text(json.dumps(info, indent=2, default=str))
        print(f"{tag}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
