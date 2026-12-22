#!/usr/bin/env python3
"""
Why do unseen-station predictions fail? TreeSHAP for LightGBM (seed 42, same pipeline as run_full.py)
at the stations with the largest unseen gap and one well-behaved contrast station per network.
For each station: mean signed and absolute SHAP per feature on that station's test period, for the
seen and the unseen model, plus the station's mean residual (bias).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4

hcmc_csv, delhi_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

cases = []
df, pol, met, split = P.load_hcmc(hcmc_csv)
df, _ = RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)
cases.append(("HCMC", df, met, split, ["S5", "S4", "S2"]))
df, pol, met, split = P4.load_delhi(delhi_dir)
df, _ = RF.mask_stuck(P.regularize(df), ["PM2.5"] + pol + met)
cases.append(("Delhi", df, met, split, ["AshokVihar", "DCStadium"]))

rows = []
for city, df, met, split, stations in cases:
    d, feats = P.build_t2(df, met)
    d = d.dropna(subset=["y", "net_mean"])
    tr_all, te_all = d[d["t"] < split], d[d["t"] >= split]
    m_seen = RF.fit_lgb(tr_all, feats, 42)
    for s in stations:
        te = te_all[te_all["station"] == s]
        ds, _ = P.build_t2(df[df["station"] != s], met)  # strict: aggregates rebuilt without s
        ds = ds.dropna(subset=["y", "net_mean"]); tr = ds[ds["t"] < split]
        m_un = RF.fit_lgb(tr, feats, 42)
        for setting, m in [("seen", m_seen), ("unseen", m_un)]:
            ex = shap.TreeExplainer(m)
            sv = ex.shap_values(te[feats])
            pred = m.predict(te[feats])
            base = float(np.atleast_1d(ex.expected_value)[0])
            for j, f in enumerate(feats):
                rows.append({"city": city, "station": s, "setting": setting, "feature": f,
                             "mean_shap": float(sv[:, j].mean()), "mean_abs_shap": float(np.abs(sv[:, j]).mean()),
                             "station_feature_mean": float(te[f].mean()),
                             "train_feature_mean": float(tr[f].mean()) if setting == "unseen" else float(tr_all[f].mean())})
            rows.append({"city": city, "station": s, "setting": setting, "feature": "_summary",
                         "mean_shap": float(pred.mean() - base), "mean_abs_shap": np.nan,
                         "station_feature_mean": float(te["y"].mean()), "train_feature_mean": float(pred.mean())})
        print(city, s, "done", flush=True)

r = pd.DataFrame(rows)
r.to_csv(out / "shap_cases.csv", index=False)
pd.set_option("display.width", 220)
for (c, s), g in r[r.feature != "_summary"].groupby(["city", "station"]):
    w = g.pivot(index="feature", columns="setting", values="mean_shap")
    w["abs_unseen"] = g[g.setting == "unseen"].set_index("feature")["mean_abs_shap"]
    w["station_mean"] = g[g.setting == "unseen"].set_index("feature")["station_feature_mean"]
    w["train_mean"] = g[g.setting == "unseen"].set_index("feature")["train_feature_mean"]
    summ = r[(r.city == c) & (r.station == s) & (r.feature == "_summary")].set_index("setting")
    print(f"\n== {c} {s}: true mean {summ.loc['unseen', 'station_feature_mean']:.1f}, "
          f"pred mean seen {summ.loc['seen', 'train_feature_mean']:.1f} / unseen {summ.loc['unseen', 'train_feature_mean']:.1f}")
    print(w.sort_values("abs_unseen", ascending=False).head(8).round(2).to_string())
