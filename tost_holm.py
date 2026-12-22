#!/usr/bin/env python3
"""Equivalence (TOST) and difference tests of learned models against no-training baselines, strict LOSO.
For each network, learned model and reference baseline, the effect is the mean over held-out stations of
RMSE_model / RMSE_baseline - 1 (unseen setting; LightGBM and MLP RMSE averaged over three seeds).
Equivalence margin: +-2 %, fixed before the test was computed. Station bootstrap (5000 resamples).
p_TOST = max of the two one-sided bootstrap p-values; p_diff = two-sided bootstrap p for effect = 0.
Holm correction is applied across all tests of each family (TOST family; difference family).
Usage: python tost_holm.py <strict_main_dir> <group_out_dir> <out_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sm, go, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
MARGIN, B = 0.02, 5000
rng = np.random.default_rng(11)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


rows, per = [], []
for net in NETS:
    d = pd.read_parquet(sm / net / f"pred_{net}.parquet")
    st = sorted(d.station.unique())
    tab = {}
    for s in st:
        x = d[d.station == s]
        one = x[x.model == x.model.iloc[0]]
        one = one[one.seed == one.seed.iloc[0]]
        r = {"NetworkMean": rmse(one.y, one.net_mean), "NetworkMedian": rmse(one.y, one.net_median)}
        for m, g in x.groupby("model"):
            r[m] = float(np.mean([rmse(h.y, h.p_unseen) for _, h in g.groupby("seed")]))
        tab[s] = r
    T = pd.DataFrame(tab).T
    f = go / f"group_out_{net}.csv"
    if f.exists():
        G = pd.read_csv(f)
        G = G[G.design == "loso"].set_index("station")
        for c in ["idw", "kriging"]:
            if f"rmse_{c}" in G:
                T[c.upper() if c == "idw" else "Kriging"] = G[f"rmse_{c}"].reindex(T.index)
    bases = [c for c in ["NetworkMean", "NetworkMedian", "IDW", "Kriging"] if c in T and T[c].notna().all()]
    best = min(bases, key=lambda c: T[c].mean())
    T["network"] = net; per.append(T.reset_index(names="station"))
    for m in [c for c in ["Ridge", "LightGBM", "MLP"] if c in T]:
        for ref in sorted({"NetworkMedian", best}):
            rel = (T[m] / T[ref] - 1).values
            n = len(rel)
            idx = rng.integers(0, n, (B, n))  # same resamples for both measures
            bt = rel[idx].mean(1)
            est = rel.mean()
            p_lo = (np.sum(bt <= -MARGIN) + 1) / (B + 1)  # H0: effect <= -2 %
            p_hi = (np.sum(bt >= MARGIN) + 1) / (B + 1)   # H0: effect >= +2 %
            p_d = min(1.0, 2 * min((np.sum(bt <= 0) + 1) / (B + 1), (np.sum(bt >= 0) + 1) / (B + 1)))
            lo90, hi90 = np.percentile(bt, [5, 95]); lo95, hi95 = np.percentile(bt, [2.5, 97.5])
            # pooled measure: ratio of network-mean RMSE (robustness check; not the pre-specified effect)
            mv, rv = T[m].values, T[ref].values
            bp = mv[idx].mean(1) / rv[idx].mean(1) - 1
            pooled = mv.mean() / rv.mean() - 1
            pp_lo, pp_hi = np.percentile(bp, [5, 95])
            p_dp = min(1.0, 2 * min((np.sum(bp <= 0) + 1) / (B + 1), (np.sum(bp >= 0) + 1) / (B + 1)))
            p_tp = max((np.sum(bp <= -MARGIN) + 1) / (B + 1), (np.sum(bp >= MARGIN) + 1) / (B + 1))
            rows.append({"network": net, "n_stations": n, "model": m, "reference": ref, "ref_is_best": ref == best,
                         "best_baseline": best, "effect_pct": 100 * est, "ci90_lo": 100 * lo90, "ci90_hi": 100 * hi90,
                         "ci95_lo": 100 * lo95, "ci95_hi": 100 * hi95, "p_tost": max(p_lo, p_hi), "p_diff": p_d,
                         "share_stations_better": float(np.mean(rel < 0)),
                         "pooled_pct": 100 * pooled, "pooled_ci90_lo": 100 * pp_lo, "pooled_ci90_hi": 100 * pp_hi,
                         "p_diff_pooled": p_dp, "p_tost_pooled": p_tp})

R = pd.DataFrame(rows)
R["p_tost_holm"] = holm(R.p_tost)
R["p_diff_holm"] = holm(R.p_diff)
R["verdict"] = np.select([R.p_tost_holm < 0.05, (R.p_diff_holm < 0.05) & (R.effect_pct < 0),
                          (R.p_diff_holm < 0.05) & (R.effect_pct > 0)],
                         ["equivalent", "better", "worse"], "inconclusive")
R["p_diff_pooled_holm"] = holm(R.p_diff_pooled)
R["p_tost_pooled_holm"] = holm(R.p_tost_pooled)
R["verdict_pooled"] = np.select([R.p_tost_pooled_holm < 0.05, (R.p_diff_pooled_holm < 0.05) & (R.pooled_pct < 0),
                                 (R.p_diff_pooled_holm < 0.05) & (R.pooled_pct > 0)],
                                ["equivalent", "better", "worse"], "inconclusive")
R.to_csv(out / "tost_holm.csv", index=False)
pd.concat(per).to_csv(out / "strict_rmse_per_station.csv", index=False)
print(R.round(3).to_string())
