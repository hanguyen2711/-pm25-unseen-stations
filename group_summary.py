#!/usr/bin/env python3
"""Summarise leave-group-out results: per network and design, mean over stations (each station averaged over
the groups in which it was hidden) of RMSE for every method and of the learned models' penalty, with 95%
station-bootstrap intervals for the penalty; compares strict leave-one-out with the main run.
Usage: python group_summary.py results_group results_full7/summary_full.csv out_dir"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

gdir, summ, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
R = pd.concat([pd.read_csv(f) for f in glob.glob(str(gdir / "group_out_*.csv"))])
S = pd.read_csv(summ)
rng = np.random.default_rng(0)


def boot(v, n=5000):
    v = np.asarray(v, float); m = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
rows = []
for net in [x for x in NETS if x in set(R.network)]:
    for design in ["loso", "20%", "50%", "cluster"]:
        g = R[(R.network == net) & (R.design == design)]
        if g.empty:
            continue
        s = g.groupby("station").mean(numeric_only=True)
        r = {"network": net, "design": design, "group_size": int(g.group_size.iloc[0]), "stations_scored": len(s)}
        for c in ["networkmean", "networkmedian", "idw", "kriging", "Ridge", "LightGBM"]:
            r[f"rmse_{c}"] = s[f"rmse_{c}"].mean() if f"rmse_{c}" in s else np.nan
        for m in ["Ridge", "LightGBM"]:
            r[f"pen_{m}"], r[f"pen_{m}_lo"], r[f"pen_{m}_hi"] = boot(100 * (s[f"rmse_{m}"] / s[f"seen_{m}"] - 1))
        base = {c: r[f"rmse_{c}"] for c in ["networkmean", "networkmedian", "idw", "kriging"] if not np.isnan(r[f"rmse_{c}"])}
        r["best_baseline"] = min(base, key=base.get)
        r["best_learned"] = min(["Ridge", "LightGBM"], key=lambda m: r[f"rmse_{m}"])
        if design == "loso":
            x = S[(S.tag == net) & (S.model == "Ridge")]
            r["main_run_pen_Ridge"] = x.gap_mean_pct.iloc[0] if len(x) else np.nan
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(out / "group_out_summary.csv", index=False)
pd.set_option("display.width", 260)
print(T.round(2).to_string(index=False))

# LaTeX: penalty by design, and best methods
L = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
     r" & \multicolumn{4}{c}{Ridge penalty (\%)} & \multicolumn{4}{c}{LightGBM penalty (\%)} & \multicolumn{2}{c}{Best at 50\% hidden} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",
     r"Network & 1 & 20\% & 50\% & clus. & 1 & 20\% & 50\% & clus. & baseline & learned \\", r"\midrule"]
NAMES = {"networkmean": "Mean", "networkmedian": "Median", "idw": "IDW", "kriging": "Kriging"}
for net in [x for x in NETS if x in set(T.network)]:
    t = T[T.network == net].set_index("design")
    cell = lambda d, m: f"{t.loc[d, f'pen_{m}']:+.1f}" if d in t.index else "--"
    b50 = t.loc["50%"]
    L.append(f"{net} & {cell('loso','Ridge')} & {cell('20%','Ridge')} & {cell('50%','Ridge')} & {cell('cluster','Ridge')} & "
             f"{cell('loso','LightGBM')} & {cell('20%','LightGBM')} & {cell('50%','LightGBM')} & {cell('cluster','LightGBM')} & "
             f"{NAMES[b50.best_baseline]} {b50['rmse_' + b50.best_baseline]:.2f} & {b50.best_learned} {b50['rmse_' + b50.best_learned]:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_groupout.tex").write_text("\n".join(L) + "\n")

L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Network & Mean & Median & IDW & Kriging & Ridge & LightGBM \\", r"\midrule"]
for net in [x for x in NETS if x in set(T.network)]:
    t = T[(T.network == net) & (T.design == "loso")].iloc[0]
    vals = [t[f"rmse_{c}"] for c in ["networkmean", "networkmedian", "idw", "kriging", "Ridge", "LightGBM"]]
    best = np.nanmin(vals)
    L.append(f"{net} & " + " & ".join("--" if np.isnan(v) else (r"\textbf{" + f"{v:.2f}" + "}" if v == best else f"{v:.2f}") for v in vals) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_strict_loso.tex").write_text("\n".join(L) + "\n")
