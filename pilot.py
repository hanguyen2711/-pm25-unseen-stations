#!/usr/bin/env python3
"""
Pilot: does a PM2.5 model trained at some monitoring stations work at a station it has never seen?

Two tasks, two cities (Beijing 12 stations, Ho Chi Minh City 6 stations):
  T1 forecast  : predict PM2.5(t+h), h in {1, 24}, from the station's own recent PM2.5, other pollutants,
                 weather and calendar. Scenario: a newly installed sensor with no training history.
  T2 estimate  : estimate PM2.5(t) at a location WITHOUT a PM sensor, from weather, calendar and the
                 PM2.5 readings of the OTHER stations at time t (network aggregates). "Virtual sensor".

For every target station s:
  seen   : model trained on the train period of ALL stations, including s
  unseen : model trained on the train period of all stations EXCEPT s (leave-one-station-out)
Both are tested on the test period of s only. Train/test is a time split (no random shuffling).
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAGS = [0, 1, 2, 3, 6, 12, 24]


def load_beijing(folder):
    fs = sorted(Path(folder).glob("**/PRSA_Data_*_20130301-20170228.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["t"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.rename(columns={"TEMP": "temp", "PRES": "pres", "DEWP": "dewp", "RAIN": "rain", "WSPM": "wspm"})
    wd_map = {d: i * 22.5 for i, d in enumerate(
        ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}
    ang = np.deg2rad(df["wd"].map(wd_map))
    df["wd_sin"], df["wd_cos"] = np.sin(ang), np.cos(ang)
    pol = ["PM10", "SO2", "NO2", "CO", "O3"]
    met = ["temp", "pres", "dewp", "rain", "wspm", "wd_sin", "wd_cos"]
    df = df[["station", "t", "PM2.5"] + pol + met]
    split = pd.Timestamp("2016-03-01")
    return df, pol, met, split


def load_hcmc(path):
    df = pd.read_csv(path)
    df["t"] = pd.to_datetime(df["date"], format="%d-%m-%Y %H:%M")
    df["station"] = "S" + df["Station_No"].astype(str)
    df = df.rename(columns={"Temperature": "temp", "Humidity": "hum"})
    pol = ["TSP", "O3", "CO", "NO2", "SO2"]
    met = ["temp", "hum"]
    df = df[["station", "t", "PM2.5"] + pol + met]
    split = pd.Timestamp("2022-01-01")
    return df, pol, met, split


def regularize(df):
    """Put every station on a complete hourly grid so that lags are true hour offsets."""
    out = []
    for s, g in df.groupby("station"):
        g = g.drop_duplicates("t").set_index("t").sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
        g["station"] = s
        out.append(g.rename_axis("t").reset_index())
    return pd.concat(out, ignore_index=True)


def calendar(df):
    h, m, dow = df["t"].dt.hour, df["t"].dt.month, df["t"].dt.dayofweek
    df["h_sin"], df["h_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["m_sin"], df["m_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    df["dow"] = dow
    return ["h_sin", "h_cos", "m_sin", "m_cos", "dow"]


def build_t1(df, pol, met, h):
    df = df.sort_values(["station", "t"]).copy()
    g = df.groupby("station")["PM2.5"]
    for L in LAGS:
        df[f"pm_lag{L}"] = g.shift(L)
    df["y"] = g.shift(-h)
    cal = calendar(df)
    feats = [f"pm_lag{L}" for L in LAGS] + pol + met + cal
    return df, feats


def build_t2(df, met):
    """Network aggregates of the OTHER stations' PM2.5 at the same hour (leave-self-out)."""
    df = df.sort_values(["station", "t"]).copy()
    wide = df.pivot(index="t", columns="station", values="PM2.5")
    rows = []
    for s in wide.columns:
        others = wide.drop(columns=s)
        agg = pd.DataFrame({
            "t": wide.index,
            "station": s,
            "net_mean": others.mean(axis=1).values,
            "net_median": others.median(axis=1).values,
            "net_min": others.min(axis=1).values,
            "net_max": others.max(axis=1).values,
            "net_std": others.std(axis=1).values,
            "net_n": others.notna().sum(axis=1).values,
        })
        rows.append(agg)
    net = pd.concat(rows, ignore_index=True)
    df = df.merge(net, on=["t", "station"], how="left")
    df["y"] = df["PM2.5"]
    cal = calendar(df)
    feats = ["net_mean", "net_median", "net_min", "net_max", "net_std", "net_n"] + met + cal
    return df, feats


def models(seed):
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)),
        "LightGBM": lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                      min_child_samples=50, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=2),
    }


def metrics(y, p, hi):
    e = p - y
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
           "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}
    m = y > hi
    out["n_high"] = int(m.sum())
    out["mae_high"] = float(np.mean(np.abs(e[m]))) if m.any() else float("nan")
    out["bias_high"] = float(np.mean(e[m])) if m.any() else float("nan")
    return out


def run(df, feats, split, task, city, hi, seed, extra_baseline=None):
    d = df.dropna(subset=["y"]).copy()
    if task.startswith("T1"):
        d = d.dropna(subset=["pm_lag0"])
    else:
        d = d.dropna(subset=["net_mean"])
    train_all, test_all = d[d["t"] < split], d[d["t"] >= split]
    rows = []
    # 'seen' model is the same for every target station: train once
    fitted_seen = {}
    for name, mdl in models(seed).items():
        fitted_seen[name] = mdl.fit(train_all[feats], train_all["y"])
    for s in sorted(d["station"].unique()):
        te = test_all[test_all["station"] == s]
        if len(te) == 0:
            continue
        tr_un = train_all[train_all["station"] != s]
        for name, mdl in models(seed).items():
            p_seen = fitted_seen[name].predict(te[feats])
            p_un = mdl.fit(tr_un[feats], tr_un["y"]).predict(te[feats])
            for setting, p in [("seen", p_seen), ("unseen", p_un)]:
                rows.append({"city": city, "task": task, "station": s, "model": name, "setting": setting,
                             **metrics(te["y"].values, p, hi)})
        if extra_baseline is not None:
            nm, col = extra_baseline
            p = te[col].values
            ok = ~np.isnan(p)
            rows.append({"city": city, "task": task, "station": s, "model": nm, "setting": "no-training",
                         **metrics(te["y"].values[ok], p[ok], hi)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beijing", required=True)
    ap.add_argument("--hcmc", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows, info = [], {}
    for city, (df, pol, met, split), hi in [
        ("Beijing", load_beijing(a.beijing), 75.0),
        ("HCMC", load_hcmc(a.hcmc), 50.0),
    ]:
        df = regularize(df)
        info[city] = {"stations": int(df["station"].nunique()), "start": str(df["t"].min()),
                      "end": str(df["t"].max()), "split": str(split), "high_threshold": hi}
        for h in (1, 24):
            d1, f1 = build_t1(df, pol, met, h)
            all_rows += run(d1, f1, split, f"T1_forecast_h{h}", city, hi, a.seed,
                            extra_baseline=("Persistence", "pm_lag0"))
            print(city, "T1 h", h, "done", flush=True)
        d2, f2 = build_t2(df, met)
        all_rows += run(d2, f2, split, "T2_virtual_sensor", city, hi, a.seed,
                        extra_baseline=("NetworkMean", "net_mean"))
        print(city, "T2 done", flush=True)

    res = pd.DataFrame(all_rows)
    res.to_csv(out / "pilot_per_station.csv", index=False)
    (out / "data_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
