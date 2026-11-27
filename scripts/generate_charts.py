#!/usr/bin/env python3
"""
Reproduces the summary charts in ./figures/ from ./data/econometric_results.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "text.color": "#0F172A",
    "axes.labelcolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

BLUE = "#2563EB"
RED = "#DC2626"
LIGHT_SLATE = "#94A3B8"
DARK = "#0F172A"
TEAL = "#0D9488"
GRID = "#F1F5F9"


def add_header(ax, title, subtitle):
    ax.text(0.0, 1.14, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=18.5, fontweight="bold", color=DARK)
    ax.text(0.0, 1.055, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=12.5, color="#64748B")


def clean_axes(ax, ygrid=True, xgrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", length=0, labelsize=12.5, pad=9)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=1.3, zorder=0)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=1.3, zorder=0)
    ax.set_axisbelow(True)


def save_chart(fig, name):
    out = FIG_DIR / f"{name}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.38, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    with open(DATA_DIR / "econometric_results.json") as f:
        res = json.load(f)

    # 1. Contemporaneous Grade Flip
    contemp = res["zero_survivorship_contemporaneous"]
    p910 = [r["p9_10_nm"] for r in contemp]
    p7 = [r["p7_nm"] for r in contemp]
    eras = ["2017–2021", "2022–2024", "2025\n(100M+ Certs)", "2026\n(135M+ Certs)"]
    x = np.arange(len(eras))

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    clean_axes(ax, ygrid=True)
    ax.axvline(1.5, color="#94A3B8", linestyle="--", linewidth=1.4, zorder=1)
    ax.text(1.55, 73, "Jan 2025 Rule Change", fontsize=11, color="#475569", fontweight="medium")
    ax.plot(x, p910, color=BLUE, linewidth=4.2, marker="o", markersize=10.5, zorder=4)
    ax.plot(x, p7, color=RED, linewidth=4.2, marker="o", markersize=10.5, zorder=4)
    for i, (v9, v7) in enumerate(zip(p910, p7)):
        off9 = 5.0 if i < 2 else (-6.8 if i == 2 else 5.0)
        off7 = -6.5 if i < 2 else (5.2 if i == 2 else 5.2)
        ax.text(i, v9 + off9, f"{v9:.0f}%", ha="center", va="center", fontsize=13.5, fontweight="bold", color=BLUE)
        ax.text(i, v7 + off7, f"{v7:.0f}%", ha="center", va="center", fontsize=13.5, fontweight="bold", color=RED)
    ax.text(3.12, p910[-1], "PSA 9 or 10", fontsize=13.5, fontweight="bold", color=BLUE, va="center")
    ax.text(3.12, p7[-1], "PSA 7", fontsize=13.5, fontweight="bold", color=RED, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels(eras, fontsize=12, fontweight="medium")
    ax.set_ylim(-4, 82)
    ax.set_xlim(-0.25, 3.78)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=11.5, color="#64748B")
    add_header(ax, "Clean Lv.X Submissions Flipped From 9s/10s to 7s", "Share of newly graded Near-Mint+ (PSA 7–10) English Lv.X cards")
    save_chart(fig, "x_finding1_grade_flip")

    # 2. Iso-Age 16-20 Years Old
    iso_16_20 = [r for r in res["iso_age_matrix"] if r["age_band"] == "16-20 yrs"]
    vals = [r["p9_10_nm"] for r in iso_16_20]
    periods = ["Pre-2020", "2020–2021", "2022–2024", "2025", "2026"]
    xp = np.arange(len(periods))
    colors = [BLUE, BLUE, BLUE, RED, RED]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    clean_axes(ax, ygrid=True)
    bars = ax.bar(xp, vals, width=0.54, color=colors, zorder=3)
    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.4, zorder=2)
    ax.plot([0, 2], [83.5, 83.5], color=BLUE, linewidth=1.8)
    ax.plot([0, 0], [81.5, 83.5], color=BLUE, linewidth=1.8)
    ax.plot([2, 2], [81.5, 83.5], color=BLUE, linewidth=1.8)
    ax.text(1.0, 86.2, "~71% for 8 straight years", ha="center", va="bottom", fontsize=12, fontweight="bold", color=BLUE)
    for bar, val, c in zip(bars, vals, colors):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=14, fontweight="bold", color=c)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=11.5, color="#64748B")
    ax.set_xticks(xp)
    ax.set_xticklabels(periods, fontsize=12.5, fontweight="medium")
    add_header(ax, "Card Age Isn't Why Grades Dropped", "PSA 9 & 10 rate on English Pokémon holos graded when 16–20 years old")
    save_chart(fig, "x_finding2_same_age_holos")

    # 3. Expected Value
    egv = res["economic_valuation_impact"]["expected_graded_value_by_regime"]
    evs = [egv[0]["expected_value_full_usd"], egv[1]["expected_value_full_usd"], egv[3]["expected_value_full_usd"], egv[4]["expected_value_full_usd"]]
    regimes = ["Pre-2020\nStandards", "2020–2021\nStandards", "2025\nStandards", "2026\nStandards"]
    xr = np.arange(len(regimes))
    bar_colors = [TEAL, BLUE, "#F59E0B", RED]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    clean_axes(ax, ygrid=True)
    bars = ax.bar(xr, evs, width=0.52, color=bar_colors, zorder=3)
    for bar, val, c in zip(bars, evs, bar_colors):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 100, f"${val:,.0f}", ha="center", va="bottom", fontsize=14.5, fontweight="bold", color=c)
    ax.annotate(
        "–74% vs. 2020–21\n–89% vs. Pre-2020",
        xy=(3, 860),
        xytext=(2.35, 2250),
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF2F2", edgecolor="#FECACA", lw=1.2),
        arrowprops=dict(arrowstyle="->", color=RED, lw=2.2),
    )
    ax.set_ylim(0, 4200)
    ax.set_yticks([0, 1000, 2000, 3000, 4000])
    ax.set_yticklabels(["$0", "$1,000", "$2,000", "$3,000", "$4,000"], fontsize=11.5, color="#64748B")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=12.5, fontweight="medium")
    add_header(ax, "Same Physical Card, Fraction of the Expected Value", "Expected value of submitting one clean English Lv.X card (at today's market prices)")
    save_chart(fig, "x_finding5_expected_value")


if __name__ == "__main__":
    main()
