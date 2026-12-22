#!/usr/bin/env python3
"""Ridge penalty vs number of stations: random subsets (strict) and full networks.
Usage: python fig_stations_v7.py results_sub_strict/sub_strict_station.csv results_strict/summary_full.csv out.png"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

st, summ, out = sys.argv[1:4]
X = pd.read_csv(st); X = X[X.model == "Ridge"]
sub = X.groupby(["network", "k", "rep"]).pen.mean().reset_index()
S = pd.read_csv(summ); S = S[S.model == "Ridge"].set_index("tag")
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
COL = {"Seoul": "#257de0", "Slovenia": "#f47230", "Beijing": "#00b894"}
OFF = {"Seoul": -0.25, "Slovenia": 0.0, "Beijing": 0.25}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(7.2, 3.9))
for n, g in sub.groupby("network"):
    ax.scatter(g.k + OFF[n], 100 * g.pen, s=22, color=COL[n], alpha=0.75, label=f"{n} subsets", zorder=3,
               edgecolor="white", linewidth=0.6)
    m = g.groupby("k").pen.mean()
    ax.plot(m.index + OFF[n], 100 * m.values, color=COL[n], lw=1.5, zorder=2)
info = {n: int(S.loc[n, "n_stations"]) for n in NETS}
six = {"Delhi": 4, "Hyderabad": 9, "Bengaluru": -1, "HCMC": -8}
for n in NETS:
    x, y = info[n], S.loc[n, "gap_mean_pct"]
    if n in six:
        x = x - 0.7
        ax.scatter(x, y, s=36, color=INK, zorder=4)
        ax.annotate(n, (x, y), xytext=(-6, six[n] - 3), textcoords="offset points", fontsize=8, color=INK, ha="right")
    else:
        ax.scatter(x, y, s=36, color=INK, zorder=4, label="full network" if n == "Seoul" else None)
        ax.annotate(n, (x, y), xytext=(0, 6), textcoords="offset points", fontsize=8, color=INK, ha="center")
ax.set_xlim(3, 26.5)
ax.set_xticks([6, 9, 12, 15, 18, 21, 25])
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Number of stations in the network or subset")
ax.set_ylabel("Ridge unseen vs. seen RMSE (%)")
ax.grid(color=GRID, zorder=0)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=180)
print("ok")
