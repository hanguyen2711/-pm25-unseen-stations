#!/usr/bin/env python3
"""Summaries of the strict station-count experiment and of its mechanism.
Penalty per subset = mean over its stations of RMSE_unseen / RMSE_seen - 1 (Ridge; LightGBM averaged over seeds).
Mechanism: how corr(station, median of the others), the median's RMSE and the nearest distance change with k,
and whether they account for the effect of k in a station-level regression (log k vs log k + mechanism terms).
Usage: python subsample_strict_summary.py <results_sub2> <strict_main_dir> <out_dir>"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sub, sm, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
X = pd.concat([pd.read_csv(f) for f in glob.glob(str(sub / "*_k*_r*.csv"))])
X = X[X.model.isin(["Ridge", "LightGBM"])]
w = X.pivot_table(index=["tag", "k", "rep", "station", "model", "seed"], columns="setting", values="rmse").reset_index()
w["pen"] = w.unseen / w.seen - 1
st = w.groupby(["tag", "k", "rep", "station", "model"]).pen.mean().reset_index()
st["network"] = st.tag.str.split("_k").str[0]
mech = X.drop_duplicates(["tag", "station"])[["tag", "station", "corr_median", "rmse_median"] +
                                             (["nearest_km"] if "nearest_km" in X else [])]
st = st.merge(mech, on=["tag", "station"], how="left")
# nearest distance within the subset, computed afterwards where coordinates were added later (Slovenia)
import importlib.util as _u
_s = _u.spec_from_file_location("go", Path(__file__).resolve().parent / "group_out_lib.py")
GO = _u.module_from_spec(_s); _s.loader.exec_module(GO)
subsets = X.drop_duplicates("tag").set_index("tag").subset.str.split(";")
if "nearest_km" not in st:
    st["nearest_km"] = np.nan
for i, r in st[st.nearest_km.isna()].iterrows():
    c = GO.coords_for(r.network)
    if c:
        st.at[i, "nearest_km"] = min(GO.haversine(c[r.station], c[o]) for o in subsets[r.tag] if o != r.station)
st.to_csv(out / "sub_strict_station.csv", index=False)

# subset-level summary, with the full network (strict main run) as the last row
rows = []
for (net, model, k), g in st.groupby(["network", "model", "k"]):
    s = g.groupby("rep").pen.mean()
    r = {"network": net, "model": model, "k": int(k), "n_subsets": len(s), "pen_mean": s.mean(), "pen_min": s.min(),
         "pen_max": s.max(), "corr_median": g.corr_median.mean(), "rmse_median": g.rmse_median.mean()}
    if g.nearest_km.notna().any():
        r["nearest_km"] = g.nearest_km.mean()
    rows.append(r)
for net in st.network.unique():
    M = pd.read_csv(sm / net / "per_station_full.csv")
    for model in ["Ridge", "LightGBM"]:
        m = M[M.model == model].pivot_table(index=["station", "seed"], columns="setting", values="rmse")
        pen = (m.unseen / m.seen - 1).groupby("station").mean()
        rows.append({"network": net, "model": model, "k": int(M.station.nunique()), "n_subsets": 1,
                     "pen_mean": pen.mean(), "pen_min": pen.mean(), "pen_max": pen.mean()})
S = pd.DataFrame(rows).sort_values(["network", "model", "k"])
S.to_csv(out / "sub_strict_summary.csv", index=False)
print(S.round(3).to_string())

# mechanism regressions (station level, subsets only), cluster-robust by subset
res = []
for (net, model), g in st.groupby(["network", "model"]):
    g = g.dropna(subset=["corr_median"]).copy()
    g["logk"] = np.log(g.k); g["cl"] = g.k.astype(str) + "_" + g.rep.astype(str)
    g["pen100"] = 100 * g.pen
    terms = ["corr_median", "np.log(rmse_median)"] + (["np.log(nearest_km)"] if g.get("nearest_km") is not None and g.nearest_km.notna().all() else [])
    for name, f in [("logk", "pen100 ~ logk"), ("logk+mech", "pen100 ~ logk + " + " + ".join(terms))]:
        fit = smf.ols(f, g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cl)[0]})
        res.append({"network": net, "model": model, "spec": name, "b_logk": fit.params["logk"],
                    "ci_lo": fit.conf_int().loc["logk", 0], "ci_hi": fit.conf_int().loc["logk", 1],
                    "r2": fit.rsquared, "n": int(fit.nobs),
                    **{f"b_{t}": fit.params[t] for t in terms if t in fit.params}})
    # how the mechanism variables move with k
    for v in ["corr_median", "rmse_median"] + (["nearest_km"] if "nearest_km" in g and g.nearest_km.notna().all() else []):
        r = np.corrcoef(g.logk, g[v])[0, 1]
        res.append({"network": net, "model": model, "spec": f"corr(logk,{v})", "b_logk": r})
R = pd.DataFrame(res); R.to_csv(out / "sub_strict_mechanism.csv", index=False)
print(R.round(3).to_string())
