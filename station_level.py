#!/usr/bin/env python3
"""Station-level analysis: which stations lose accuracy at unseen-station evaluation?
For every station of the seven networks (82 stations), compute on the TRAINING period:
  corr_net   : correlation of the station's PM2.5 with the mean of the other stations
  level_dev  : |station mean / mean of the other stations - 1|
and, where coordinates exist, nearest_km. Response: per-station unseen-station penalty (%) of Ridge and
LightGBM (seed-averaged). Mixed-effects model with a random intercept per network (statsmodels MixedLM),
predictors standardised over stations. corr_net and level_dev need data from the station itself, so they
explain failures rather than predict them for a location without a monitor.
Usage: python station_level.py <beijing> <hcmc_csv> <delhi> <seoul_info> <seoul_stations> <slovenia> <india_sel>
                               <results_full5> <results_india> <results_base7> <out_dir>"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4
bj, hc, dl, s_info, s_st, sl, ind, r5, ri, rb, out = sys.argv[1:12]
out = Path(out); out.mkdir(parents=True, exist_ok=True)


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
        yield c, P.regularize(pd.read_csv(Path(ind) / f"city_{c}.csv", parse_dates=["t"])), pd.Timestamp("2019-07-01")


rows = []
for net, df, split in nets():
    w = df[df.t < split].pivot(index="t", columns="station", values="PM2.5")
    for s in w.columns:
        oth = w.drop(columns=s).mean(axis=1)
        ok = w[s].notna() & oth.notna()
        rows.append({"network": net, "station": s, "n_stations": w.shape[1],
                     "corr_net": float(np.corrcoef(w[s][ok], oth[ok])[0, 1]),
                     "level_dev": float(abs(w[s].mean() / w.drop(columns=s).stack().mean() - 1))})
    print(net, flush=True)
F = pd.DataFrame(rows)

M = pd.concat([pd.read_csv(Path(r5) / "per_station_full.csv")] +
              [pd.read_csv(Path(ri) / c / "per_station_full.csv") for c in ["Bengaluru", "Hyderabad"]])
B = pd.read_csv(Path(rb) / "baselines_all_per_station.csv")[["network", "station", "nearest_km"]]
out_rows = []
for m in ["Ridge", "LightGBM"]:
    x = M[M.model == m].groupby(["tag", "station", "setting"]).rmse.mean().unstack()
    x["gap_pct"] = 100 * (x.unseen / x.seen - 1)
    x = x.reset_index().rename(columns={"tag": "network"})[["network", "station", "gap_pct"]]
    J = F.merge(x, on=["network", "station"]).merge(B, on=["network", "station"], how="left")
    J["model"] = m
    out_rows.append(J)
J = pd.concat(out_rows)
J.to_csv(out / "station_level_data.csv", index=False)

res = []
for m in ["Ridge", "LightGBM"]:
    d = J[J.model == m].copy()
    for v in ["corr_net", "level_dev"]:
        d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std()
    fit = smf.mixedlm("gap_pct ~ corr_net_z + level_dev_z", d, groups=d["network"]).fit(reml=True)
    ci = fit.conf_int()
    for term in ["corr_net_z", "level_dev_z"]:
        res.append({"model": m, "term": term, "coef_pct_per_sd": fit.params[term], "lo": ci.loc[term, 0],
                    "hi": ci.loc[term, 1], "p": fit.pvalues[term], "n_stations": len(d), "n_networks": d.network.nunique()})
    for v in ["corr_net", "level_dev", "nearest_km"]:
        e = d.dropna(subset=[v])
        rho, p = spearmanr(e[v], e.gap_pct)
        res.append({"model": m, "term": f"spearman_{v}", "coef_pct_per_sd": rho, "p": p, "n_stations": len(e),
                    "n_networks": e.network.nunique()})
R = pd.DataFrame(res); R.to_csv(out / "station_level_results.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
