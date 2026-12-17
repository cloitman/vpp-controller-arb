"""Figures for the planner vs. arbitrageur welfare comparison.

Reads results/ written by compare.py and writes two PNGs to figures/.
Run from the repository root:  uv run python analysis/welfare_comparison/plot.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
res = HERE / "results"
out = HERE / "figures"
out.mkdir(exist_ok=True)
df = pd.read_csv(res / "welfare_results.csv").rename(columns={
    "capacity_mwh": "cap", "savings_planner": "W_planner", "savings_arbitrage": "W_arb",
    "expected_profit_arbitrage": "naive_profit"})
alloc_df = pd.read_csv(res / "allocation_by_node.csv")

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ---------- Figure 1: welfare gain vs capacity ----------
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
x = df["cap"]
ax.fill_between(x, df["W_arb"], df["W_planner"], color=BLUE, alpha=0.08, lw=0)
ax.plot(x, df["naive_profit"], color=GRAY, lw=2, ls=(0, (4, 3)))
ax.plot(x, df["W_planner"], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.plot(x, df["W_arb"], color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
xe = x.iloc[-1] + 0.4
ax.text(xe, df["naive_profit"].iloc[-1], "Arbitrageurs' expected profit\n(at Stage 1 prices)", color=TEXT2, va="center", fontsize=9.5)
ax.text(xe, df["W_planner"].iloc[-1] + 8, "Social planner", color=TEXT, va="center", fontsize=10.5, fontweight="bold")
ax.text(xe, df["W_arb"].iloc[-1] - 12, "Naive arbitrageurs", color=TEXT, va="center", fontsize=10.5, fontweight="bold")
for cap in (2.0, 8.0, 14.0, 20.0, 26.0):
    r = df[df.cap == cap].iloc[0]
    ax.annotate(f"{r.W_arb / r.W_planner:.0%}", (cap, r.W_arb), xytext=(0, -16), textcoords="offset points",
                ha="center", color=TEXT2, fontsize=9)
ax.text(0, 1.02, "Percent labels: arbitrage savings as a share of planner savings. One spring day, 13-bus feeder.", transform=ax.transAxes, color=TEXT2, fontsize=9)
ax.set_xlim(0, 37)
ax.set_xticks(range(0, 28, 4))
ax.spines["bottom"].set_bounds(0, 26)
ax.set_ylim(0, max(df["naive_profit"].max(), df["W_planner"].max()) * 1.1)
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Total battery capacity budget (MWh)")
ax.set_ylabel("Generation cost saved vs. no batteries ($/day)")
ax.set_title("Who sites the batteries matters: planner vs. naive arbitrageurs", loc="left", color=TEXT, fontsize=12.5, pad=24)
fig.tight_layout()
fig.savefig(out / "welfare_vs_capacity.png", facecolor="white")

# ---------- Figure 2: allocation by node, small multiples ----------
caps = [6.0, 12.0, 26.0]
nodes = np.arange(13)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=150, sharey=True)
ymax = alloc_df[alloc_df.capacity_mwh.isin(caps)][["planner_mwh", "arbitrage_mwh"]].max().max() * 1.12
w = 0.4
for ax, cap in zip(axes, caps):
    sub = alloc_df[alloc_df.capacity_mwh == cap].sort_values("node")
    a = np.clip(sub["arbitrage_mwh"].to_numpy(), 0, None)
    p = np.clip(sub["planner_mwh"].to_numpy(), 0, None)
    ax.bar(nodes - w / 2 - 0.02, p, w, color=BLUE, edgecolor="white", linewidth=0)
    ax.bar(nodes + w / 2 + 0.02, a, w, color=ORANGE, edgecolor="white", linewidth=0)
    ax.set_title(f"{float(cap):.0f} MWh budget", loc="left", color=TEXT, fontsize=11)
    ax.set_xticks(nodes)
    ax.set_xlabel("Node")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for g in (0, 3, 9):
        ax.get_xticklabels()[g].set_fontweight("bold")
axes[0].set_ylabel("Installed capacity (MWh)")
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
fig.legend(handles, ["Social planner", "Naive arbitrageurs"], loc="upper right", ncol=2, frameon=False, fontsize=10)
fig.text(0.01, 0.01, "Bold node numbers have generation (0 = substation).", color=TEXT2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(out / "allocation_planner_vs_arbitrage.png", facecolor="white")
print(f"wrote figures to {out}")
