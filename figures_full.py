#!/usr/bin/env python3
"""Figures for the full run (static PNG, light surface, default validated slots 1-3)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res = Path(sys.argv[1])
S = pd.read_csv(res / "summary_full.csv")
r = pd.read_csv(res / "per_station_full.csv")
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
COL = {"Ridge": ORANGE, "LightGBM": BLUE, "MLP": AQUA}
NAME = {"Seoul": "Seoul", "Beijing": "Bắc Kinh", "Delhi": "Delhi", "HCMC": "TP.HCM"}
CLEAN = ["Seoul", "Beijing", "Delhi", "HCMC"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})

# Fig 1: heterogeneity vs unseen gap, with station-bootstrap 95% CI
fig, ax = plt.subplots(figsize=(7.6, 4.6))
off = {"Ridge": -0.0025, "LightGBM": 0.0, "MLP": 0.0025}
for m in ["Ridge", "LightGBM", "MLP"]:
    sub = S[(S.model == m) & S.tag.isin(CLEAN)].set_index("tag").loc[CLEAN]
    x = sub.cv_station_means + off[m]
    ax.errorbar(x, sub.gap_mean_pct, yerr=[sub.gap_mean_pct - sub.gap_ci_lo, sub.gap_ci_hi - sub.gap_mean_pct],
                fmt="o", ms=8, color=COL[m], ecolor=COL[m], elinewidth=2, capsize=0, label=m, zorder=3,
                mec="white", mew=1.5)
for t in CLEAN:
    x = S[(S.tag == t)].cv_station_means.iloc[0]
    y = S[(S.tag == t)].gap_ci_hi.max()
    ax.annotate(NAME[t], (x, y), xytext=(0, 6), textcoords="offset points", ha="center", color=INK)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Mức khác biệt giữa các trạm (hệ số biến thiên của PM2.5 trung bình theo trạm)")
ax.set_ylabel("Sai số tăng khi gặp trạm chưa thấy (% RMSE)")
ax.grid(color=GRID, zorder=0)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Mạng lưới càng không đồng nhất, mô hình càng sai ở trạm mới\n(trung bình theo trạm, 3 seed; thanh = khoảng tin cậy 95% bootstrap theo trạm)",
             loc="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(res / "fig1_heterogeneity_vs_gap.png", dpi=180)

# Fig 2: unseen model vs NetworkMean
fig, ax = plt.subplots(figsize=(7.6, 4.2))
w = 0.26
for k, m in enumerate(["Ridge", "LightGBM", "MLP"]):
    sub = S[(S.model == m) & S.tag.isin(CLEAN)].set_index("tag").loc[CLEAN]
    x = np.arange(len(CLEAN)) + (k - 1) * (w + 0.02)
    ax.bar(x, sub.unseen_vs_networkmean_pct, width=w, color=COL[m], label=m, zorder=3)
    ax.errorbar(x, sub.unseen_vs_networkmean_pct,
                yerr=[sub.unseen_vs_networkmean_pct - sub.vs_nm_ci_lo, sub.vs_nm_ci_hi - sub.unseen_vs_networkmean_pct],
                fmt="none", ecolor=INK2, elinewidth=1, zorder=4)
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(range(len(CLEAN)))
ax.set_xticklabels([NAME[t] for t in CLEAN])
ax.set_ylabel("RMSE ở trạm chưa thấy so với\n'trung bình các trạm khác' (%)")
ax.grid(axis="y", color=GRID, zorder=0)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Ở trạm mới, mô hình học máy không thắng cách đơn giản nhất\n(> 0: kém hơn lấy trung bình các trạm khác)",
             loc="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(res / "fig2_vs_network_mean.png", dpi=180)

# Fig 3: data quality effects
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
labels, vals = [], []
for tag, lab in [("HCMC_raw", "Dữ liệu thô"), ("HCMC", "Đã loại cảm biến đứng")]:
    sub = S[(S.tag == tag) & (S.model == "LightGBM")].iloc[0]
    labels.append(lab)
    vals.append((sub.rmse_seen, sub.rmse_unseen))
x = np.arange(2)
ax.bar(x - 0.2, [v[0] for v in vals], 0.38, color=BLUE, label="Đã thấy trạm", zorder=3)
ax.bar(x + 0.2, [v[1] for v in vals], 0.38, color=ORANGE, label="Chưa thấy trạm", zorder=3)
for i, v in enumerate(vals):
    ax.text(i - 0.2, v[0] + 0.2, f"{v[0]:.1f}", ha="center", color=INK, fontsize=9)
    ax.text(i + 0.2, v[1] + 0.2, f"{v[1]:.1f}", ha="center", color=INK, fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("RMSE (µg/m³), LightGBM")
ax.grid(axis="y", color=GRID, zorder=0)
ax.set_ylim(0, max(max(v) for v in vals) * 1.3)
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("TP.HCM: lỗi cảm biến làm kết quả 'đã thấy' đẹp giả", loc="left", fontsize=10, color=INK)
ax = axes[1]
vals = []
for tag in ["Seoul_raw", "Seoul"]:
    vals.append(S[(S.tag == tag) & (S.model == "Ridge")].iloc[0].rmse_unseen)
ax.bar([0, 1], vals, 0.5, color=["#9c9c9c", BLUE], zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.6, f"{v:.1f}", ha="center", color=INK, fontsize=9)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Giữ số đo bị thiết bị\nđánh dấu lỗi", "Đã loại số đo lỗi"])
ax.set_ylabel("RMSE ở trạm chưa thấy (µg/m³), Ridge")
ax.grid(axis="y", color=GRID, zorder=0)
ax.set_title("Seoul: ~3% số đo lỗi làm sai số tăng khoảng 7 lần", loc="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(res / "fig3_data_quality.png", dpi=180)
print("ok")
