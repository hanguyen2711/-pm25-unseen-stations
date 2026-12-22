#!/usr/bin/env python3
"""
Virtual-sensor pilot on four monitoring networks (Beijing, Seoul, Delhi, HCMC).
Task T2 only: estimate PM2.5 at station s, hour t, without any pollutant reading from s,
from weather, calendar and the other stations' PM2.5 at t. Seen vs leave-one-station-out,
chronological train/test split. Also reports network heterogeneity and a frozen-sensor audit.
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pilot", HERE / "pilot.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def load_delhi(folder):
    fs = sorted(glob.glob(str(Path(folder) / "**" / "*_Hourly.csv"), recursive=True))
    out = []
    for f in fs:
        d = pd.read_csv(f)
        d["station"] = Path(f).name.replace("_Hourly.csv", "")
        d["t"] = pd.to_datetime(d[["year", "month", "day", "hour"]].astype(int))
        out.append(d)
    df = pd.concat(out, ignore_index=True)
    ang = np.deg2rad(df["WD"])
    df["wd_sin"], df["wd_cos"] = np.sin(ang), np.cos(ang)
    df = df.rename(columns={"AT": "temp", "BP": "pres", "SR": "srad", "RH": "hum", "WS": "wspm"})
    pol = ["PM10", "NO", "NO2", "SO2", "Ozone", "CO", "NH3"]
    met = ["temp", "pres", "srad", "hum", "wspm", "wd_sin", "wd_cos"]
    return df[["station", "t", "PM2.5"] + pol + met], pol, met, pd.Timestamp("2019-04-01")


def load_seoul(path):
    s = pd.read_csv(path)
    s["t"] = pd.to_datetime(s["datetime"])
    s = s.rename(columns={"region": "station", "PM25": "PM2.5", "wind_speed": "wspm", "precipitation": "rain"})
    pol = ["PM10"]
    met = ["wspm", "rain"]
    return s[["station", "t", "PM2.5"] + pol + met], pol, met, pd.Timestamp("2020-01-01")


def heterogeneity(df):
    w = df.pivot_table(index="t", columns="station", values="PM2.5")
    c = w.corr(min_periods=300).values
    iu = np.triu_indices_from(c, 1)
    lvl = w.mean()
    return {"mean_pairwise_corr": float(np.nanmean(c[iu])), "min_pairwise_corr": float(np.nanmin(c[iu])),
            "cv_station_means": float(lvl.std() / lvl.mean()), "pm25_station_mean_min": float(lvl.min()),
            "pm25_station_mean_max": float(lvl.max())}


def stuck_share(df, cols, L=24):
    rows = {}
    for s, g in df.sort_values("t").groupby("station"):
        r = {}
        for c in cols:
            x = g[c].round(1)
            grp = (x != x.shift()).cumsum()
            run = x.groupby(grp).transform("size")
            r[c] = round(float(((run >= L) & x.notna()).mean() * 100), 1)
        rows[s] = r
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beijing", required=True)
    ap.add_argument("--hcmc", required=True)
    ap.add_argument("--delhi", required=True)
    ap.add_argument("--seoul", required=True)
    ap.add_argument("--out", default="results4")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    nets = {
        "Beijing": (P.load_beijing(a.beijing), 75.0, True),
        "Seoul": (load_seoul(a.seoul), 35.0, False),   # Seoul file is not a continuous hourly series
        "Delhi": (load_delhi(a.delhi), 75.0, True),
        "HCMC": (P.load_hcmc(a.hcmc), 50.0, True),
    }
    rows, info = [], {}
    for city, ((df, pol, met, split), hi, regular) in nets.items():
        if regular:
            df = P.regularize(df)
        het = heterogeneity(df)
        st = stuck_share(df, ["PM2.5"] + pol + met)
        st.to_csv(out / f"stuck_{city}.csv")
        d2, f2 = P.build_t2(df, met)
        n_tr = int((d2.dropna(subset=["y", "net_mean"])["t"] < split).sum())
        n_te = int((d2.dropna(subset=["y", "net_mean"])["t"] >= split).sum())
        info[city] = {"stations": int(df["station"].nunique()), "start": str(df["t"].min()), "end": str(df["t"].max()),
                      "split": str(split), "train_rows": n_tr, "test_rows": n_te, **het,
                      "max_stuck_pct_any_var": float(st.values.max())}
        rows += P.run(d2, f2, split, "T2_virtual_sensor", city, hi, a.seed, extra_baseline=("NetworkMean", "net_mean"))
        print(city, json.dumps(info[city]), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "per_station.csv", index=False)
    (out / "network_info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()


def load_seoul_raw(info_csv, station_csv, clean=True):
    """Kaggle 'Air Pollution in Seoul' (2017-2019). PM2.5 = item code 9.
    clean=True keeps only instrument status 0 (normal) and non-negative values."""
    i = pd.read_csv(info_csv)
    p = i[i["Item code"] == 9].copy()
    names = pd.read_csv(station_csv).set_index("Station code")["Station name(district)"]
    p["station"] = p["Station code"].map(names)
    p["t"] = pd.to_datetime(p["Measurement date"])
    p["PM2.5"] = p["Average value"].where(p["Average value"] >= 0)
    if clean:
        p.loc[p["Instrument status"] != 0, "PM2.5"] = np.nan
    return p[["station", "t", "PM2.5"]], [], [], pd.Timestamp("2019-01-01")


def load_slovenia(folder):
    """Vrbancic (2026), Mendeley Data 10.17632/p86hnykz3d.2: 21 stations, hourly, 2024-05-02 to 2025-12-11.
    PM10 is the only other pollutant. The column labelled 'precipitation' ranges 21-100 (probably relative
    humidity); it is used as given. Wind direction (about half missing) and cloud labels are not used.
    Split fixed before modelling: test from 2025-06-01."""
    fs = sorted(glob.glob(str(Path(folder) / "E*.csv")))
    out = []
    for f in fs:
        d = pd.read_csv(f)
        d["station"] = Path(f).stem
        d["t"] = pd.to_datetime(d["datetime"])
        out.append(d)
    df = pd.concat(out, ignore_index=True)
    df = df.rename(columns={"temperature": "temp", "pressure": "pres", "wind_speed": "wspm"})
    pol = ["PM10"]
    met = ["temp", "rain", "pres", "precipitation", "wspm"]
    return df[["station", "t", "PM2.5"] + pol + met], pol, met, pd.Timestamp("2025-06-01")
