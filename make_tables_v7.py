#!/usr/bin/env python3
"""Tables for paper v7 (strict leave-one-station-out), generated from result files.
Usage: python make_tables_v7.py <results_strict> <results_base_strict> <results_group2> <results_sp_strict>
                                <results_tost> <results_sub_strict> <out_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rs, rb, rg, rsp, rt, rsub, out = map(Path, sys.argv[1:8])
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
NICE = {"Slovenia": "Slovenia$^{a}$", "Bengaluru": "Bengaluru$^{b}$", "Hyderabad": "Hyderabad$^{b}$"}
S = pd.read_csv(rs / "summary_full.csv")
B = pd.read_csv(rb / "baselines_all_per_station.csv")
SP = pd.read_csv(rsp / "spatial_models_compare_spdyn.csv")
SL = pd.read_csv(Path("results_splearn_sum3") / "splearn_summary.csv")
VLAB = {"+sp": "+sp.", "+sp+xy": "+sp.+xy", "RK": "RK"}
f = lambda v: "--" if pd.isna(v) else f"{v:.2f}"

# baselines vs learned (strict LOSO)
L = [r"\begin{tabular}{lrrrrrll}", r"\toprule",
     r" & \multicolumn{5}{c}{No-training baselines} & \multicolumn{2}{c}{Best learned model} \\",
     r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
     r"Network & Mean & Median & Nearest & IDW & Kriging & main runs & with spatial information \\", r"\midrule"]
for n in NETS:
    b = B[B.network == n]
    G = pd.read_csv(rg / f"group_out_{n}.csv"); G = G[G.design == "loso"]
    vals = {"Mean": b.rmse_networkmean.mean(), "Median": b.rmse_networkmedian.mean(),
            "Nearest": b.rmse_nearest.mean() if b.rmse_nearest.notna().all() else np.nan,
            "IDW": b.rmse_idw.mean() if b.rmse_idw.notna().all() else np.nan,
            "Kriging": G.rmse_kriging.mean() if "rmse_kriging" in G and G.rmse_kriging.notna().all() else np.nan}
    best = min((v, k) for k, v in vals.items() if not np.isnan(v))[1]
    cells = [(r"\textbf{" + f(v) + "}") if (not np.isnan(v) and f(v) == f(vals[best])) else f(v) for k, v in vals.items()]
    s = S[(S.tag == n) & S.model.isin(["Ridge", "LightGBM", "MLP"])].set_index("model").rmse_unseen
    q = SL[(SL.network == n) & (SL.variant != "base")]
    q = q.loc[q.rmse.idxmin()]
    l1 = f"{s.idxmin()} {s.min():.2f}"
    l2 = f"{q.model} {VLAB[q.variant]} {q.rmse:.2f}"
    L.append(f"{NICE.get(n, n)} & " + " & ".join(cells) + f" & {l1} & {l2} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_baselines.tex").write_text("\n".join(L) + "\n")

# TOST against the best baseline
T = pd.read_csv(rt / "tost_holm.csv")
MARK = {"worse": r"$^{\dagger}$", "better": r"$^{*}$", "equivalent": r"$^{\ddagger}$", "inconclusive": ""}
L = [r"\begin{tabular}{llrrr}", r"\toprule",
     r"Network & Best baseline & Ridge & LightGBM & MLP \\", r"\midrule"]
for n in NETS:
    t = T[(T.network == n) & T.ref_is_best].set_index("model")
    cell = lambda m: (f"{t.loc[m, 'effect_pct']:+.1f} [{t.loc[m, 'ci90_lo']:+.1f}, {t.loc[m, 'ci90_hi']:+.1f}]"
                      + MARK[t.loc[m, "verdict"]] + f" ({t.loc[m, 'pooled_pct']:+.1f})")
    L.append(f"{NICE.get(n, n)} & {t.best_baseline.iloc[0].replace('Network', '')} & {cell('Ridge')} & {cell('LightGBM')} & {cell('MLP')} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_tost.tex").write_text("\n".join(L) + "\n")

# station-count experiment
U = pd.read_csv(rsub / "sub_strict_summary.csv")
L = [r"\begin{tabular}{llrrrr}", r"\toprule",
     r"Network & Stations & Ridge & LightGBM & Median corr. & Median RMSE \\", r"\midrule"]
for n in [x for x in ["Seoul", "Slovenia", "Beijing"] if x in set(U.network)]:
    u = U[U.network == n]
    for i, k in enumerate(sorted(u.k.unique())):
        r = u[(u.k == k) & (u.model == "Ridge")].iloc[0]; g = u[(u.k == k) & (u.model == "LightGBM")].iloc[0]
        rng_ = lambda x: (f"{100 * x.pen_mean:+.1f} [{100 * x.pen_min:+.1f}, {100 * x.pen_max:+.1f}]" if x.n_subsets > 1
                          else f"{100 * x.pen_mean:+.1f}")
        mech = f"{r.corr_median:.3f} & {r.rmse_median:.2f}" if r.n_subsets > 1 else "-- & --"
        lab = f"{k} (all)" if r.n_subsets == 1 else str(k)
        L.append(f"{n if i == 0 else ''} & {lab} & {rng_(r)} & {rng_(g)} & {mech} \\\\")
    L.append(r"\midrule" if n != "Beijing" else r"\bottomrule")
if L[-1] == r"\midrule":
    L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
(out / "tab_subsample.tex").write_text("\n".join(L) + "\n")
for x in ["tab_baselines", "tab_tost", "tab_subsample"]:
    print((out / f"{x}.tex").read_text())
