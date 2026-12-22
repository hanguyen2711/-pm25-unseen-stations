#!/usr/bin/env python3
"""Compare results for frozen-run thresholds 12/24/48 h (Ridge, LightGBM seed 42).

24 h comes from the main run (results_full), seed 42 only, so all three use the same seed.
Usage: python stuck_sensitivity.py results_full results_stuck out_dir
"""
import json
import sys
from pathlib import Path

import pandas as pd

main_res, stuck_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
NETS = ["Beijing", "Delhi", "HCMC"]


def load(per_station_csv, info_json, L):
    r = pd.read_csv(per_station_csv)
    r = r[r.tag.isin(NETS) & r.model.isin(["Ridge", "LightGBM", "NetworkMean"])]
    r = r[(r.model != "LightGBM") | (r.seed == 42)]
    info = json.loads(Path(info_json).read_text())
    rows = []
    for tag in NETS:
        x = r[r.tag == tag]
        nm = x[x.model == "NetworkMean"].groupby("station").rmse.mean()
        masked = info[tag]["masked_values"]
        n_masked = sum(v for v in masked.values()) if isinstance(masked, dict) else None
        for m in ["Ridge", "LightGBM"]:
            y = x[x.model == m].groupby(["station", "setting"]).rmse.mean().unstack()
            rows.append({"L": L, "network": tag, "model": m,
                         "rmse_seen": y["seen"].mean(), "rmse_unseen": y["unseen"].mean(),
                         "gap_pct": 100 * (y["unseen"] / y["seen"] - 1).mean(),
                         "vs_nm_pct": 100 * (y["unseen"] / nm.reindex(y.index) - 1).mean(),
                         "values_masked": n_masked})
    return rows


rows = load(main_res / "per_station_full.csv", main_res / "network_info_full.json", 24)
NETS[:] = [n for n in NETS if all((stuck_root / f"L{L}_{n}" / "done").exists() for L in (12, 48))]
for L in (12, 48):
    parts = [stuck_root / f"L{L}_{n}" for n in NETS]
    tmp = stuck_root / f"_merged_L{L}"
    tmp.mkdir(exist_ok=True)
    pd.concat([pd.read_csv(p / "per_station_full.csv") for p in parts]).to_csv(tmp / "per_station_full.csv", index=False)
    info = {}
    for p in parts:
        info.update(json.loads((p / "network_info_full.json").read_text()))
    (tmp / "network_info_full.json").write_text(json.dumps(info))
    rows += load(tmp / "per_station_full.csv", tmp / "network_info_full.json", L)
rows = [r for r in rows if r["network"] in NETS]
T = pd.DataFrame(rows).sort_values(["network", "model", "L"])
T.to_csv(out / "stuck_sensitivity.csv", index=False)
print(T.round(2).to_string(index=False))

L_ = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
      r" & & \multicolumn{3}{c}{$\Delta$ unseen vs.\ seen (\%)} & \multicolumn{3}{c}{Unseen vs.\ NetworkMean (\%)} \\",
      r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
      r"Network & Model & 12 h & 24 h & 48 h & 12 h & 24 h & 48 h \\", r"\midrule"]
for tag in NETS:
    for i, m in enumerate(["Ridge", "LightGBM"]):
        g = T[(T.network == tag) & (T.model == m)].set_index("L")
        L_.append(f"{tag if i == 0 else ''} & {m} & " + " & ".join(f"{g.loc[k, 'gap_pct']:+.1f}" for k in (12, 24, 48))
                  + " & " + " & ".join(f"{g.loc[k, 'vs_nm_pct']:+.1f}" for k in (12, 24, 48)) + r" \\")
L_ += [r"\bottomrule", r"\end{tabular}"]
(out / "tab_stuck.tex").write_text("\n".join(L_) + "\n")
