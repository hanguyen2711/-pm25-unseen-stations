#!/usr/bin/env python3
"""Learned models with vs. without spatial inputs, at unseen stations, against NetworkMean and IDW.
Per-station values are averaged over seeds; percentages are mean per-station RMSE ratios with 95% station-bootstrap
intervals. Usage: python spatial_models_compare.py results_full results_sp results_spatial out_dir"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

base_dir, sp_dir, idw_dir, out = map(Path, sys.argv[1:5])
SUF = sys.argv[5] if len(sys.argv) > 5 else "_spatial"
out.mkdir(parents=True, exist_ok=True)
NETS = ["Seoul", "Slovenia", "Beijing", "Delhi", "HCMC", "Bengaluru", "Hyderabad"]
base = pd.read_csv(base_dir / "per_station_full.csv")
sp = pd.concat([pd.read_csv(sp_dir / n / "per_station_full.csv") for n in NETS if (sp_dir / n / "done").exists()])
idw = pd.read_csv(idw_dir / "baselines_all_per_station.csv").set_index(["network", "station"])
rng = np.random.default_rng(0)


def boot(v, n=5000):
    v = np.asarray(v, float)
    m = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_station(df, tag, model):
    x = df[(df.tag == tag) & (df.model == model)]
    return x.groupby(["station", "setting"]).rmse.mean().unstack()


rows = []
for net in NETS:
    if not (sp_dir / net / "done").exists():
        continue
    nm = base[(base.tag == net) & (base.model == "NetworkMean")].set_index("station").rmse
    iw = idw.loc[net].rmse_idw
    for m in ["Ridge", "LightGBM", "MLP"]:
        b, s = per_station(base, net, m), per_station(sp, f"{net}{SUF}", m)
        st = b.index
        r = {"network": net, "model": m, "unseen_base": b.unseen.mean(), "unseen_spatial": s.unseen.reindex(st).mean(),
             "rmse_networkmean": nm.reindex(st).mean(), "rmse_idw": iw.reindex(st).mean()}
        for key, v in [("spatial_vs_base", 100 * (s.unseen.reindex(st) / b.unseen - 1)),
                       ("spatial_vs_nm", 100 * (s.unseen.reindex(st) / nm.reindex(st) - 1)),
                       ("spatial_vs_idw", 100 * (s.unseen.reindex(st) / iw.reindex(st) - 1)),
                       ("spatial_gap", 100 * (s.unseen.reindex(st) / s.seen.reindex(st) - 1))]:
            r[key], r[key + "_lo"], r[key + "_hi"] = boot(v.values)
        r["beats_idw_stations"] = int((s.unseen.reindex(st) < iw.reindex(st)).sum())
        r["stations"] = len(st)
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / f"spatial_models_compare{SUF}.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(2).to_string(index=False))

L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"Network & Model & Unseen RMSE & With spatial inputs & Change (\%) & vs.\ NetworkMean (\%) & vs.\ IDW (\%) \\",
     r"\midrule"]
for net in [n for n in NETS if n in set(T.network)]:
    g = T[T.network == net]
    for i, (_, r) in enumerate(g.iterrows()):
        L.append(f"{net if i == 0 else ''} & {r.model} & {r.unseen_base:.2f} & {r.unseen_spatial:.2f} & "
                 f"{r.spatial_vs_base:+.1f} [{r.spatial_vs_base_lo:+.1f}, {r.spatial_vs_base_hi:+.1f}] & "
                 f"{r.spatial_vs_nm:+.1f} [{r.spatial_vs_nm_lo:+.1f}, {r.spatial_vs_nm_hi:+.1f}] & "
                 f"{r.spatial_vs_idw:+.1f} [{r.spatial_vs_idw_lo:+.1f}, {r.spatial_vs_idw_hi:+.1f}] \\\\")
    L.append(r"\midrule" if net != [n for n in NETS if n in set(T.network)][-1] else r"\bottomrule")
L.append(r"\end{tabular}")
(out / f"tab_spatial_models{SUF}.tex").write_text("\n".join(L) + "\n")
