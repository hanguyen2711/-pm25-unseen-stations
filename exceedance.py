#!/usr/bin/env python3
"""Practical check: detection of days whose 24-h mean PM2.5 exceeds 35 ug/m3 (the US EPA 24-hour standard),
for LightGBM (seed 42) at seen vs unseen stations and for NetworkMean, test period.
A day counts if at least 18 hourly values are present. Also MAE and mean bias of hourly estimates.
Each prediction file is first checked against the per-station RMSE of the main results.
Usage: python exceedance.py <out_dir> <results_full5_per_station.csv> <results_india_dir> net=parquet ..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
main = pd.concat([pd.read_csv(sys.argv[2])] +
                 [pd.read_csv(Path(sys.argv[3]) / c / "per_station_full.csv") for c in ["Bengaluru", "Hyderabad"]])
THR = 35.0
rows = []
for arg in sys.argv[4:]:
    net, pq = arg.split("=", 1)
    d = pd.read_parquet(pq)
    if "model" in d:  # strict runs store every model and seed
        d = d[(d.model == "LightGBM") & (d.seed == 42)].copy()
    ref = main[(main.tag == net) & (main.model == "LightGBM") & (main.seed == 42)]
    for setting, col in [("seen", "p_seen"), ("unseen", "p_unseen")]:
        chk = d.groupby("station").apply(lambda g: np.sqrt(np.mean((g.y - g[col]) ** 2)), include_groups=False)
        r = ref[ref.setting == setting].set_index("station").rmse.reindex(chk.index)
        assert np.allclose(chk.values, r.values, atol=1e-6), (net, setting, float((chk - r).abs().max()))
    d["day"] = pd.to_datetime(d["t"]).dt.floor("D")
    day = d.groupby(["station", "day"]).agg(n=("y", "size"), y=("y", "mean"), seen=("p_seen", "mean"),
                                            unseen=("p_unseen", "mean"), nm=("net_mean", "mean"))
    day = day[day.n >= 18]
    obs = day.y > THR
    r = {"network": net, "station_days": len(day), "exceed_days": int(obs.sum())}
    for k in ["seen", "unseen", "nm"]:
        pred = day[k] > THR
        r[f"recall_{k}"] = (pred & obs).sum() / max(1, obs.sum())
        r[f"false_alarm_{k}"] = (pred & ~obs).sum() / max(1, (~obs).sum())
        r[f"mae_{k}"] = float(np.mean(np.abs(d["y"] - d[{"seen": "p_seen", "unseen": "p_unseen", "nm": "net_mean"}[k]])))
        r[f"bias_{k}"] = float(np.mean(d[{"seen": "p_seen", "unseen": "p_unseen", "nm": "net_mean"}[k]] - d["y"]))
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(out / "exceedance.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
