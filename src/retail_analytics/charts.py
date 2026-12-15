"""Static charts (PNG) for the README and interactive charts (Plotly) for the dashboard."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, PURPLE, GREY, INK, MUTED = "#2563eb", "#7c3aed", "#98a2b3", "#1d2433", "#667085"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#d0d5dd",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#eaecf0",
    "grid.linewidth": 0.8, "legend.frameon": False, "font.family": "DejaVu Sans",
})


def money(v: float) -> str:
    return f"£{v / 1e6:.1f}M" if abs(v) >= 1e6 else f"£{v / 1e3:.0f}k" if abs(v) >= 1e3 else f"£{v:,.0f}"


def monthly_revenue(monthly: pd.Series, path):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(monthly))
    ax.bar(x, monthly.values / 1e6, color=BLUE, width=0.72)
    ax.set_xticks(x[::2], [p.strftime("%b %y") for p in monthly.index[::2]], rotation=0)
    ax.set_ylabel("Revenue (£ million)")
    ax.set_title("Monthly revenue: a strong peak every autumn, ahead of Christmas")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def rfm_segments(summary: pd.DataFrame, path):
    s = summary.iloc[::-1]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(y + 0.19, s["share_of_customers"] * 100, height=0.36, color=GREY, label="Share of customers")
    ax.barh(y - 0.19, s["share_of_revenue"] * 100, height=0.36, color=BLUE, label="Share of revenue")
    ax.set_yticks(y, s.index)
    ax.set_xlabel("%")
    ax.set_title("RFM segments: Champions are 14% of customers and half the revenue")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def cohort_heatmap(retention: pd.DataFrame, path, months: int = 12):
    r = retention.loc[:, 1:months]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(r.values * 100, cmap="Blues", vmin=0, vmax=40, aspect="auto")
    ax.set_xticks(range(r.shape[1]), [str(c) for c in r.columns])
    ax.set_yticks(range(r.shape[0]), r.index)
    ax.set_xlabel("Months since first purchase")
    ax.set_title("Cohort retention: share of each month's new customers who bought again")
    ax.grid(False)
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = r.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.28 else INK)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="% of cohort")
    fig.savefig(path)
    plt.close(fig)


def clv_holdout(validation: pd.DataFrame, path):
    x = np.arange(len(validation))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(x, validation["actual"], marker="o", color=GREY, lw=2, label="Actual")
    ax.plot(x, validation["predicted"], marker="o", color=BLUE, lw=2, label="BG/NBD prediction")
    ax.set_xticks(x, validation.index)
    ax.set_xlabel("Repeat purchases in the calibration period")
    ax.set_ylabel("Purchases in the 26-week holdout\n(mean per customer)")
    ax.set_title("CLV model check: predicted vs actual purchases in a holdout period")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def clv_by_segment(by_segment: pd.Series, path):
    s = by_segment.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(s.index, s.values, color=PURPLE, height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v, i, f"  {money(v)}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Median expected revenue in the next 12 months (£, discounted)")
    ax.set_title("Customer lifetime value by RFM segment")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)
