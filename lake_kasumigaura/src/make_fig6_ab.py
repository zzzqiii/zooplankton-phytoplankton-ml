# -*- coding: utf-8 -*-
"""Draft of Fig 6 panels a & b (Kasumigaura, final narrative 2026-11-26).

a  Gain ladder: 6 targets x three bars (Env / Comb5 = +concurrent zoo /
   ZooConcClim = +concurrent & monthly-mean archive zoo), OOF R2, yearblock
   x 20 repeats, whiskers = 2.5-97.5 percentile over repeats, stars = paired
   Nadeau-Bengio p vs Env (from summary_reg.csv).
b  Information-staleness decay (answers R1-4): the 8 sampling-scheme variants
   ordered by mean information age, y = paired delta R2 vs Env per target.
   Filled marker = p_vs_Env < 0.05, open = n.s.; direct labels at line ends.

Style mirrors china_rerun figures (Arial 8, ink #0b0b0b, Env blue #99b7d6,
red family #bd675c for zoo-added sets). Panels c-f (ablation / SHAP) join
once run_ablation.py / run_shap.py results return.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
RES = os.path.join(PKG, "results")
FIGDIR = os.path.join(PKG, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8,
    "axes.edgecolor": "#0b0b0b", "axes.linewidth": 0.8,
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "xtick.color": "#0b0b0b", "ytick.color": "#0b0b0b",
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "pdf.fonttype": 42,
})
INK, GRID = "#0b0b0b", "#e1e0d9"
ENV_BLUE, COMB_RED, CONC_CLIM_RED = "#99b7d6", "#bd675c", "#8a4136"

TARGETS = ["Chl", "Total_Phyto", "Cyanobacteriota", "Bacillariophyta",
           "Chlorophyta", "Cryptophyta"]
TLAB = {"Chl": "Chl-a", "Total_Phyto": "Total phyto.",
        "Cyanobacteriota": "Cyanobacteriota",
        "Bacillariophyta": "Bacillariophyta", "Chlorophyta": "Chlorophyta",
        "Cryptophyta": "Cryptophyta"}
TCOL = {"Chl": "#0b0b0b", "Total_Phyto": "#9c27b0",
        "Cyanobacteriota": "#2e9aa6", "Bacillariophyta": "#b08a3e",
        "Chlorophyta": "#64ab62", "Cryptophyta": "#8e5fa8"}

gain = pd.read_csv(os.path.join(RES, "gain_reg.csv"))
summ = pd.read_csv(os.path.join(RES, "summary_reg.csv"))
stale = pd.read_csv(os.path.join(RES, "staleness.csv")).set_index("block")


def stars(p):
    return ("***" if p < 1e-3 else "**" if p < 1e-2 else
            "*" if p < 0.05 else "n.s.")


def srow(tg, fs):
    r = summ[(summ.target == tg) & (summ.featset == fs)]
    return r.iloc[0] if len(r) else None


# ---------------------------------------------------------------- panel a
LADDER = ["Env", "Comb5", "ZooConcClim"]
LCOL = {"Env": ENV_BLUE, "Comb5": COMB_RED, "ZooConcClim": CONC_CLIM_RED}
LLAB = {"Env": "Env", "Comb5": "+ zoo (concurrent)",
        "ZooConcClim": "+ zoo (concurrent + archive)"}


def draw_ladder(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    w = 0.26
    for i, tg in enumerate(TARGETS):
        for j, fs in enumerate(LADDER):
            v = gain[(gain.target == tg) & (gain.featset == fs)]["oof_r2"]
            m = v.mean()
            lo, hi = np.percentile(v, [2.5, 97.5])
            x = i + (j - 1) * w
            ax.bar(x, m, width=w * 0.92, color=LCOL[fs], zorder=3,
                   edgecolor="#ffffff", lw=0.5)
            ax.plot([x, x], [lo, hi], color=INK, lw=0.8, zorder=4)
            if fs != "Env":
                r = srow(tg, fs)
                ax.text(x, hi + 0.012, stars(r["p_vs_Env"]), ha="center",
                        va="bottom", fontsize=5.4,
                        color=INK if r["p_vs_Env"] < 0.05 else "#52514e",
                        rotation=90 if r["p_vs_Env"] >= 0.05 else 0)
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([TLAB[t] for t in TARGETS], rotation=20,
                       ha="right", fontsize=6.4)
    ax.set_ylabel(r"$R^2_{\mathrm{OOF}}$")
    ax.set_ylim(0, 0.78)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LCOL[f])
                       for f in LADDER],
              labels=[LLAB[f] for f in LADDER], frameon=False,
              loc="upper right", fontsize=6.2, handlelength=1.1,
              handleheight=1.0, borderaxespad=0.2)


# ---------------------------------------------------------------- panel b
# two groups on one ordinal axis: reduced sampling frequency (single past
# observation, ordered by mean information age) | historical archives
# (expanding means, no new sampling). A dashed divider separates them.
FREQ = [("Comb5", "conc", "Concurrent"),
        ("ZooEvery2", "every2", "Every 2 mo"),
        ("ZooLag1", "lag1", "Most recent"),
        ("ZooEvery3", "every3", "Every 3 mo"),
        ("ZooEvery6", "every6", "Every 6 mo")]
ARCH = [("ZooClimM", "climM", "Monthly mean"),
        ("ZooClimS", "climS", "Seasonal mean"),
        ("ZooSite", "sitemean", "Site mean")]
GAP = 0.9
SCHEMES = FREQ + ARCH
XS = np.array(list(range(len(FREQ)))
              + [len(FREQ) + GAP + i for i in range(len(ARCH))])


def draw_decay(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK, lw=0.7, zorder=2)
    xdiv = len(FREQ) - 1 + (1 + GAP) / 2
    ax.axvline(xdiv, color="#9a9890", lw=0.7, ls=(0, (4, 3)), zorder=2)
    nf = len(FREQ)
    ends = []
    for tg in TARGETS:
        dy, sig = [], []
        for fs, _, _ in SCHEMES:
            r = srow(tg, fs)
            dy.append(r["d_vs_Env"])
            sig.append(r["p_vs_Env"] < 0.05)
        c = TCOL[tg]
        bold = tg == "Chl"
        lw = 1.5 if bold else 1.0
        ax.plot(XS[:nf], dy[:nf], color=c, lw=lw, zorder=3,
                alpha=1.0 if bold else 0.85)
        ax.plot(XS[nf:], dy[nf:], color=c, lw=lw, zorder=3,
                alpha=1.0 if bold else 0.85)
        for x, y, s_ in zip(XS, dy, sig):
            ax.plot(x, y, marker="o", ms=4.2 if bold else 3.6, zorder=4,
                    mfc=c if s_ else "#ffffff", mec=c, mew=1.0)
        ends.append([dy[-1], TLAB[tg], c])
    # collision-avoided direct labels at the right edge
    ends.sort(key=lambda e: e[0])
    ymin = min(e[0] for e in ends)
    pos = []
    for k, (y, lab, c) in enumerate(ends):
        yy = max(y, (pos[-1] + 0.0145) if pos else ymin - 1)
        pos.append(yy)
        ax.text(XS[-1] + 0.3, yy, lab, fontsize=6.0, color=c, va="center")
    ax.set_xticks(XS)
    labels = [f"{lab} ({stale.loc[blk, 'mean_staleness_days']:.0f} d)"
              if blk != "conc" else f"{lab} (0 d)"
              for _, blk, lab in SCHEMES]
    ax.set_xticklabels(labels, fontsize=5.8, rotation=30, ha="right")
    ax.set_xlim(-0.5, XS[-1] + 2.3)
    ax.set_ylabel(r"$\Delta R^2_{\mathrm{OOF}}$ vs Env")
    ytop = ax.get_ylim()[1]
    ax.text((XS[0] + XS[nf - 1]) / 2, ytop, "Reduced sampling\nfrequency",
            ha="center", va="top", fontsize=6.0, color="#52514e")
    ax.text((XS[nf] + XS[-1]) / 2, ytop,
            "Historical archives\n(no new sampling)",
            ha="center", va="top", fontsize=6.0, color="#52514e")


fig, (ax_a, ax_b) = plt.subplots(
    1, 2, figsize=(7.1, 2.9),
    gridspec_kw=dict(left=0.075, right=0.985, top=0.90, bottom=0.21,
                     wspace=0.30, width_ratios=[1.0, 1.15]))
draw_ladder(ax_a)
draw_decay(ax_b)
ax_a.text(-0.14, 1.05, "a", transform=ax_a.transAxes, fontsize=11,
          fontweight="bold")
ax_b.text(-0.12, 1.05, "b", transform=ax_b.transAxes, fontsize=11,
          fontweight="bold")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGDIR, f"Fig6_draft_ab.{ext}"), dpi=600,
                facecolor="white")
plt.close(fig)
print("Fig6_draft_ab written ->", FIGDIR)
