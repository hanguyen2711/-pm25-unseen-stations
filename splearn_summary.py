#!/usr/bin/env python3
"""Summary of the spatially informed learned models (strict LOSO) against the best no-training baseline.
Effect per comparison: mean over stations of RMSE_model / RMSE_best_baseline - 1, station bootstrap (5000),
two-sided p for no difference, Holm over all comparisons of this experiment. Also the pooled ratio.
Usage: python splearn_summary.py results_splearn results_tost/strict_rmse_per_station.csv results_tost/tost_holm.csv out_dir"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, per, tost, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
X = pd.concat([pd.read_csv(f) for f in glob.glob(f"{src}/*_*.csv")])
# average per-seed RMSE over seeds: columns "<model>|<variant>|<seed>" -> "<model>|<variant>"
seeded = [c for c in X.columns if c.count("|") == 2]
for key in sorted({c.rsplit("|", 1)[0] for c in seeded}):
    X[key] = X[[c for c in seeded if c.rsplit("|", 1)[0] == key]].mean(axis=1)
MODELS = [m for m in ["Ridge", "LightGBM", "MLP"] if f"{m}|base" in X]
T = pd.read_csv(per)
best = pd.read_csv(tost).drop_duplicates("network").set_index("network").best_baseline
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
VARS = ["base", "+sp", "+sp+xy", "RK"]
rng = np.random.default_rng(5)
rows = []
for n in NETS:
    x = X[X.network == n].set_index("station")
    t = T[T.network == n].set_index("station").reindex(x.index)
    b = t[best[n]]
    for m in MODELS:
        for v in VARS:
            r = x[f"{m}|{v}"] / b - 1; n_ = len(r)
            idx = rng.integers(0, n_, (5000, n_)); bt = r.values[idx].mean(1)
            p = min(1.0, 2 * min((np.sum(bt <= 0) + 1) / 5001, (np.sum(bt >= 0) + 1) / 5001))
            rows.append({"network": n, "model": m, "variant": v, "best_baseline": best[n],
                         "rmse": x[f"{m}|{v}"].mean(), "rmse_baseline": b.mean(),
                         "effect_pct": 100 * r.mean(), "ci95_lo": 100 * np.percentile(bt, 2.5),
                         "ci95_hi": 100 * np.percentile(bt, 97.5), "p": p,
                         "pooled_pct": 100 * (x[f"{m}|{v}"].mean() / b.mean() - 1),
                         "share_better": float((r < 0).mean())})
R = pd.DataFrame(rows)
new = R.variant != "base"
pv = R.loc[new, "p"].values; o = np.argsort(pv); adj = np.empty(len(pv)); run = 0
for i, j in enumerate(o):
    run = max(run, min(1, (len(pv) - i) * pv[j])); adj[j] = run
R.loc[new, "p_holm"] = adj
R["verdict"] = np.where(~new, "", np.where(R.p_holm < 0.05, np.where(R.effect_pct < 0, "better", "worse"), "inconclusive"))
R.to_csv(out / "splearn_summary.csv", index=False)
print(R.round(2).to_string())

# LaTeX table: RMSE per variant (best of Ridge/LightGBM per variant shown as model-specific rows)
NICE = {"Slovenia": "Slovenia$^{a}$", "Bengaluru": "Bengaluru$^{b}$", "Hyderabad": "Hyderabad$^{b}$"}
L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
     r"Network & Best baseline & Model & Base & +spatial & +spatial+coord. & Regr.\ kriging & Best vs.\ baseline (\%) \\", r"\midrule"]
for n in NETS:
    for k, m in enumerate(MODELS):
        g = R[(R.network == n) & (R.model == m)].set_index("variant")
        nv = g.loc[["+sp", "+sp+xy", "RK"]]
        bv = nv.effect_pct.idxmin(); e = nv.loc[bv]
        mark = {"worse": r"$^{\dagger}$", "better": r"$^{*}$"}.get(e.verdict, "")
        cells = " & ".join(f"{g.loc[v, 'rmse']:.2f}" for v in VARS)
        lab = f"{best[n].replace('Network', '')} {g.rmse_baseline.iloc[0]:.2f}" if k == 0 else ""
        L.append(f"{NICE.get(n, n) if k == 0 else ''} & {lab} & {m} & {cells} & " +
                 (f"{e.effect_pct:+.1f} [{e.ci95_lo:+.1f}, {e.ci95_hi:+.1f}]".replace("-0.0", "+0.0")) + f"{mark} \\\\")
    L.append(r"\midrule" if n != NETS[-1] else r"\bottomrule")
L.append(r"\end{tabular}")
(out / "tab_splearn.tex").write_text("\n".join(L) + "\n")
