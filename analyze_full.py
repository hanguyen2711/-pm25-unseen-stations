#!/usr/bin/env python3
"""Summaries, station-level bootstrap CIs and figures for run_full.py output."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

res = Path(sys.argv[1])
r = pd.read_csv(res / "per_station_full.csv")
info = json.loads((res / "network_info_full.json").read_text())
rng = np.random.default_rng(2026)
B = 5000

# average over seeds -> one value per tag/station/model/setting
k = ["tag", "city", "station", "model", "setting"]
s = r.groupby(k).mean(numeric_only=True).reset_index()


def boot_ci(x):
    x = np.asarray(x, float)
    bs = rng.choice(x, (B, len(x)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


out = []
for (tag, model), g in s[s.setting.isin(["seen", "unseen"])].groupby(["tag", "model"]):
    w = g.pivot(index="station", columns="setting", values="rmse")
    gap = (w["unseen"] / w["seen"] - 1) * 100
    nm = s[(s.tag == tag) & (s.model == "NetworkMean")].set_index("station")["rmse"]
    vs_nm = (w["unseen"] / nm.reindex(w.index) - 1) * 100
    hi = g.pivot(index="station", columns="setting", values="mae_high")
    lo, hi_ci = boot_ci(gap)
    lo2, hi2 = boot_ci(vs_nm)
    out.append({"tag": tag, "model": model, "n_stations": len(w),
                "rmse_seen": w["seen"].mean(), "rmse_unseen": w["unseen"].mean(),
                "gap_mean_pct": gap.mean(), "gap_ci_lo": lo, "gap_ci_hi": hi_ci,
                "gap_median_pct": gap.median(), "gap_max_pct": gap.max(), "worst_station": gap.idxmax(),
                "share_stations_worse": float((gap > 0).mean()),
                "unseen_vs_networkmean_pct": vs_nm.mean(), "vs_nm_ci_lo": lo2, "vs_nm_ci_hi": hi2,
                "mae_high_seen": hi["seen"].mean(), "mae_high_unseen": hi["unseen"].mean()})
summ = pd.DataFrame(out)
nm = s[s.model == "NetworkMean"].groupby("tag")[["rmse", "mae_high"]].mean().rename(
    columns={"rmse": "rmse_networkmean", "mae_high": "mae_high_networkmean"})
summ = summ.merge(nm, left_on="tag", right_index=True, how="left")
het = pd.DataFrame({t: {"cv_station_means": v["cv_station_means"], "mean_pairwise_corr": v["mean_pairwise_corr"]}
                    for t, v in info.items()}).T
summ = summ.merge(het, left_on="tag", right_index=True, how="left")
summ.to_csv(res / "summary_full.csv", index=False)

pd.set_option("display.width", 250)
cols = ["tag", "model", "n_stations", "rmse_seen", "rmse_unseen", "gap_mean_pct", "gap_ci_lo", "gap_ci_hi",
        "gap_max_pct", "worst_station", "unseen_vs_networkmean_pct", "vs_nm_ci_lo", "vs_nm_ci_hi", "rmse_networkmean"]
print(summ[cols].round(2).to_string(index=False))

clean = [t for t in ["Seoul", "Beijing", "Delhi", "HCMC", "Slovenia", "Bengaluru", "Hyderabad"] if t in set(summ.tag)]
import itertools
def exact_spearman(x, y):
    """Spearman rho with exact two-sided permutation p (all n! orderings)."""
    rho = spearmanr(x, y)[0]
    perms = [spearmanr(x, np.array(y)[list(pm)])[0] for pm in itertools.permutations(range(len(y)))]
    return rho, float(np.mean(np.abs(perms) >= abs(rho) - 1e-12))
rows_sp = []
print(f"\nSpearman (n={len(clean)} networks) heterogeneity vs mean gap, exact permutation p:")
for m in ["Ridge", "LightGBM", "MLP"]:
    sub = summ[(summ.model == m) & summ.tag.isin(clean)].set_index("tag").loc[clean]
    for h in ["cv_station_means", "mean_pairwise_corr"]:
        rho, p = exact_spearman(sub[h].values, sub["gap_mean_pct"].values)
        rows_sp.append({"model": m, "heterogeneity": h, "n_networks": len(clean), "rho": rho, "p_exact": p})
        print(f"  {m:8s} {h:20s} rho={rho:+.2f} p_exact={p:.3f}")
pd.DataFrame(rows_sp).to_csv(res / "spearman_networks.csv", index=False)

# season breakdown (unseen vs seen, LightGBM and Ridge)
seas_cols = [c for c in s.columns if c.startswith("rmse_") and c not in ("rmse_seen", "rmse_unseen")]
sea = s[s.tag.isin(clean) & s.model.isin(["Ridge", "LightGBM", "NetworkMean"])]
sea = sea.groupby(["tag", "model", "setting"])[seas_cols].mean().dropna(axis=1, how="all")
sea.round(2).to_csv(res / "season_full.csv")
print("\nSeason RMSE:\n", sea.round(2).to_string())
