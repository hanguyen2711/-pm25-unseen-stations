#!/usr/bin/env python3
"""Station-count experiment, strict version: random subsets of k stations (10 per k), strict leave-one-station-out
within each subset, Ridge and LightGBM with three seeds. For each held-out station we also record quantities
that could explain the effect of k: the correlation (training period) of the station with the median of the
other subset stations, the RMSE of that median at the station (test period), and the distance to the nearest
other subset station (Seoul and Beijing only; Slovenia has no coordinates).
Usage: python subsample_strict.py <net> <out_dir> <k1,k2,...> [reps]"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
spec2 = importlib.util.spec_from_file_location("go", HERE / "group_out_lib.py")
GO = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(GO)

net, out, ks = sys.argv[1], Path(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
out.mkdir(parents=True, exist_ok=True)
df, met, split = GO.load(net)
coords = GO.coords_for(net)
stations = sorted(df.station.unique())
rng = np.random.default_rng(2027)
tmp = out / "_preds"; tmp.mkdir(exist_ok=True)
for k in ks:
    for r in range(reps):
        sub = sorted(rng.choice(stations, size=k, replace=False))
        f = out / f"{net}_k{k}_r{r}.csv"
        if f.exists():
            continue
        d = df[df.station.isin(sub)].copy()
        rows, _ = RF.run_network(net, d, met, split, [42, 43, 44], ["Ridge", "LightGBM"], 80000, f"{net}_k{k}_r{r}", tmp,
                                 strict=True, df_raw=d, prep=None)
        x = pd.DataFrame(rows)
        w = d.pivot(index="t", columns="station", values="PM2.5")
        mech = []
        for s in sub:
            med = w.drop(columns=s).median(axis=1)
            trn, tst = w.index < split, w.index >= split
            ok = w[s].notna() & med.notna()
            m = {"station": s, "corr_median": float(np.corrcoef(w[s][ok & trn], med[ok & trn])[0, 1]),
                 "rmse_median": float(np.sqrt(np.mean((w[s][ok & tst] - med[ok & tst]) ** 2)))}
            if coords:
                m["nearest_km"] = float(min(GO.haversine(coords[s], coords[o]) for o in sub if o != s))
            mech.append(m)
        x = x.merge(pd.DataFrame(mech), on="station", how="left")
        x["k"], x["rep"], x["subset"] = k, r, ";".join(sub)
        x.to_csv(f, index=False)
        print(net, k, r, flush=True)
