#!/usr/bin/env python3
"""Generate LaTeX tables for the paper directly from the result files (no hand-typed numbers)."""
import json
import sys
from pathlib import Path

import pandas as pd

res, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(res / "summary_full.csv")
info = json.loads((res / "network_info_full.json").read_text())
r = pd.read_csv(res / "per_station_full.csv")
CLEAN = [t for t in ["Seoul", "Beijing", "Delhi", "HCMC", "Slovenia", "Bengaluru", "Hyderabad"] if t in set(S.tag)]
NICE = {"Seoul": "Seoul", "Beijing": "Beijing", "Delhi": "Delhi", "HCMC": "HCMC", "Slovenia": "Slovenia$^{a}$", "Bengaluru": "Bengaluru$^{b}$", "Hyderabad": "Hyderabad$^{b}$"}

# Table 1: networks
period = {"Seoul": "2017--2019", "Beijing": "2013--2017", "Delhi": "2018--2019", "HCMC": "2021--2022", "Slovenia": "2024--2025", "Bengaluru": "2018--2019", "Hyderabad": "2018--2019"}
test = {"Seoul": "2019", "Beijing": "03/2016--02/2017", "Delhi": "04/2019--10/2019", "HCMC": "01/2022--06/2022", "Slovenia": "06/2025--12/2025", "Bengaluru": "07/2019--12/2019", "Hyderabad": "07/2019--12/2019"}
weather = {"Seoul": "none", "Beijing": "T, P, dew pt, rain, wind", "Delhi": "T, P, RH, solar rad., wind",
           "HCMC": "T, RH"}
L = [r"\begin{tabular}{lrllrr}", r"\toprule",
     r"Network & Stations & Period & Test period & Mean $r$ & CV \\", r"\midrule"]
for t in CLEAN:
    i = info[t]
    L.append(f"{NICE[t]} & {i['stations']} & {period[t]} & {test[t]} & {i['mean_pairwise_corr']:.2f} & {i['cv_station_means']:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_networks.tex").write_text("\n".join(L) + "\n")

# Table 2: main results
L = [r"\begin{tabular}{llrrrr}", r"\toprule",
     r"Network & Model & Seen & Unseen & $\Delta$ unseen vs.\ seen (\%) & vs.\ NetworkMean (\%) \\", r"\midrule"]
for t in CLEAN:
    nm = S[S.tag == t].rmse_networkmean.iloc[0]
    L.append(f"{NICE[t]} & NetworkMean & \\multicolumn{{2}}{{c}}{{{nm:.2f}}} & -- & -- \\\\")
    for m in ["Ridge", "LightGBM", "MLP"]:
        x = S[(S.tag == t) & (S.model == m)].iloc[0]
        L.append(f" & {m} & {x.rmse_seen:.2f} & {x.rmse_unseen:.2f} & "
                 f"{x.gap_mean_pct:+.1f} [{x.gap_ci_lo:+.1f}, {x.gap_ci_hi:+.1f}] & "
                 f"{x.unseen_vs_networkmean_pct:+.1f} [{x.vs_nm_ci_lo:+.1f}, {x.vs_nm_ci_hi:+.1f}] \\\\")
    L.append(r"\midrule" if t != CLEAN[-1] else r"\bottomrule")
L.append(r"\end{tabular}")
(out / "tab_main.tex").write_text("\n".join(L) + "\n")

# Table 3: sensitivity (data quality, lockdown)
L = [r"\begin{tabular}{llrrr}", r"\toprule",
     r"Variant & Model & Seen & Unseen & $\Delta$ (\%) \\", r"\midrule"]
for tag, lab in [("HCMC", "HCMC, cleaned"), ("HCMC_raw", "HCMC, raw"), ("HCMC_noLockdown", "HCMC, cleaned, no lockdown in train"),
                 ("Seoul", "Seoul, flagged removed"), ("Seoul_raw", "Seoul, flagged kept"),
                 ("Delhi", "Delhi, cleaned"), ("Delhi_raw", "Delhi, raw"),
                 ("Slovenia", "Slovenia, cleaned"), ("Slovenia_raw", "Slovenia, raw")]:
    if tag not in set(S.tag):
        continue
    for m in ["Ridge", "LightGBM"]:
        x = S[(S.tag == tag) & (S.model == m)].iloc[0]
        L.append(f"{lab if m == 'Ridge' else ''} & {m} & {x.rmse_seen:.2f} & {x.rmse_unseen:.2f} & {x.gap_mean_pct:+.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_sensitivity.tex").write_text("\n".join(L) + "\n")

# Table 4: SHAP cases
sh = pd.read_csv(res / "shap" / "shap_cases.csv")
# share of test hours with an observed value, per station/feature (cleaned data), for honest labelling
import importlib.util
spec = importlib.util.spec_from_file_location("rf", Path(__file__).resolve().parent / "run_full.py")
RF = importlib.util.module_from_spec(spec); spec.loader.exec_module(RF)
obs = {}
for city, loader, args in [("HCMC", RF.P.load_hcmc, (sys.argv[3],)), ("Delhi", RF.P4.load_delhi, (sys.argv[4],))]:
    df, pol, met, split = loader(*args)
    df, _ = RF.mask_stuck(RF.P.regularize(df), ["PM2.5"] + pol + met)
    te = df[df["t"] >= split]
    for st, g in te.groupby("station"):
        for c in met:
            obs[(city, st, c)] = float(g[c].notna().mean())
FEAT = {"net_median": "network median", "net_mean": "network mean", "temp": "temperature", "hum": "humidity",
        "srad": "solar radiation", "wspm": "wind speed", "m_cos": "month (cos)", "net_min": "network min",
        "net_max": "network max", "net_std": "network s.d."}
L = [r"\begin{tabular}{llrrrp{4.6cm}}", r"\toprule",
     r"Network & Station & Obs. & Seen & Unseen & Top features (station vs.\ training mean) \\",
     r"\midrule"]
for (c, s), g in sh.groupby(["city", "station"], sort=False):
    sm = g[g.feature == "_summary"].set_index("setting")
    f = g[(g.feature != "_summary") & (g.setting == "unseen")].sort_values("mean_abs_shap", ascending=False)
    top = []
    for _, row in f.head(3).iterrows():
        share = obs.get((c, s, row.feature), 1.0)
        stv = (f"{share*100:.0f}\\% observed" if share < 0.5 else f"{row.station_feature_mean:.1f}")
        top.append(f"{FEAT.get(row.feature, row.feature)} ({stv} vs.\\ {row.train_feature_mean:.1f})")
    L.append(f"{c} & {s} & {sm.loc['unseen', 'station_feature_mean']:.1f} & {sm.loc['seen', 'train_feature_mean']:.1f} & "
             f"{sm.loc['unseen', 'train_feature_mean']:.1f} & {'; '.join(top)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_shap.tex").write_text("\n".join(L) + "\n")
print("tables written")
for f in sorted(out.glob("tab_*.tex")):
    print("----", f.name)
    print(f.read_text())
