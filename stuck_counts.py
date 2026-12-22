#!/usr/bin/env python3
"""Share of observed PM2.5 and weather-feature values masked by the frozen-run rule at 12/24/48 h.
Usage: python stuck_counts.py <beijing_dir> <hcmc_csv> <delhi_dir> <slovenia_dir> <out_csv>"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rf", HERE / "run_full.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)
P, P4 = RF.P, RF.P4
bj, hc, dl, sl, out = sys.argv[1:6]
rows = []
for net, (df, pol, met, split) in [("Beijing", P.load_beijing(bj)), ("Delhi", P4.load_delhi(dl)),
                                   ("HCMC", P.load_hcmc(hc)), ("Slovenia", P4.load_slovenia(sl))]:
    df = P.regularize(df)
    cols = ["PM2.5"] + [m for m in met if m != "rain"]
    n_obs = {c: int(df[c].notna().sum()) for c in cols}
    for L in (12, 24, 48):
        _, masked = RF.mask_stuck(df, cols, L=L)
        rows.append({"network": net, "L": L,
                     "pm25_masked_pct": 100 * masked["PM2.5"] / n_obs["PM2.5"],
                     "weather_masked_pct": 100 * sum(masked[c] for c in cols[1:]) / max(1, sum(n_obs[c] for c in cols[1:]))})
    print(net, flush=True)
T = pd.DataFrame(rows)
T.to_csv(out, index=False)
print(T.round(3).to_string(index=False))
