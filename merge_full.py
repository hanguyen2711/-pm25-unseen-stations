#!/usr/bin/env python3
"""Merge the batch outputs of run_full.py into one table (latest batch wins for each tag)."""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
order = sys.argv[2:]          # batch folders, earliest first
rows, info = {}, {}
for b in order:
    f = root / b / "per_station_full.csv"
    if not f.exists():
        continue
    r = pd.read_csv(f)
    for tag, g in r.groupby("tag"):
        rows[tag] = g
    info.update(json.loads((root / b / "network_info_full.json").read_text()))
out = pd.concat(rows.values(), ignore_index=True)
out.to_csv(root / "per_station_full.csv", index=False)
(root / "network_info_full.json").write_text(json.dumps(info, indent=2))
print(out.groupby("tag").size().to_string())
