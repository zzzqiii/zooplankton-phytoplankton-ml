# -*- coding: utf-8 -*-
"""Fig 6, full 2x3 (Kasumigaura, final narrative 2026-11-26).

a  Gain ladder: Env / +concurrent zoo (Comb5) / +concurrent & archive zoo
   (ZooConcClim), OOF R2, yearblock x 20 repeats, 2.5-97.5 pct whiskers,
   Nadeau-Bengio stars vs Env.
b  Information-staleness decay (R1-4): 8 sampling-scheme variants, delta R2
   vs Env per target; reduced-frequency group | historical-archive group.
c  Ablation: fold-internal top-1 order selection frequency (100 outer folds).
d  Ablation recovery: Env / Env + top-1 order pair / full ZooConcClim; top-1
   bar coloured by the modal selected order, recovery % above.
e  SHAP share heatmap: per-order share (conc + climM pooled) of total
   mean|SHAP|, OOF TreeSHAP, mean over 5 repeats.
f  Information-layer decomposition of total attribution: Env / zoo concurrent
   / zoo archive (monthly climatology), 100 % stacked.

Inputs: results/{gain_reg,summary_reg,staleness,ablation_oof,ablation_sel,
ablation_summary,ablation_selfreq,shap_shares,shap_layers}.csv
Style mirrors china_rerun figures (Arial 8, ink #0b0b0b, Env blue #99b7d6,
red family #bd675c / #8a4136 for zoo-added sets).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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

ZOO = ["Zoo_Ploima", "Zoo_Cyclopoida", "Zoo_Calanoida", "Zoo_Diplostraca",
       "Zoo_nauplii"]
ZLAB = {"Zoo_Ploima": "Ploima", "Zoo_Cyclopoida": "Cyclopoida",
        "Zoo_Calanoida": "Calanoida", "Zoo_Diplostraca": "Diplostraca",
        "Zoo_nauplii": "Nauplii"}
ZCOL = {"Zoo_Ploima": "#8a62a8", "Zoo_Cyclopoida": "#3f8ea3",
        "Zoo_Calanoida": "#c99f3f", "Zoo_Diplostraca": "#b85c50",
        "Zoo_nauplii": "#74a05e"}

gain = pd.read_csv(os.path.join(RES, "gain_reg.csv"))
summ = pd.read_csv(os.path.join(RES, "summary_reg.csv"))
stale = pd.read_csv(os.path.join(RES, "staleness.csv")).set_index("block")
abl_oof = pd.read_csv(os.path.join(RES, "ablation_oof.csv"))
abl_sum = pd.read_csv(os.path.join(RES, "ablation_summary.csv")).set_index("target")
selfreq = pd.read_csv(os.path.join(RES, "ablation_selfreq.csv")).set_index("target")
shares = pd.read_csv(os.path.join(RES, "shap_shares.csv")).set_index("target")
layers = pd.read_csv(os.path.join(RES, "shap_layers.csv")).set_index("target")


def stars(p):
    return ("***" if p < 1e-3 else "**" if p < 1e-2 else
            "*" if p < 0.05 else "n.s.")


def srow(tg, fs):
    r = summ[(summ.target == tg) & (summ.featset == fs)]
    return r.iloc[0] if len(r) else None


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def xticks_targets(ax, fontsize=6.0):
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([TLAB[t] for t in TARGETS], rotation=25,
                       ha="right", fontsize=fontsize)


# ---------------------------------------------------------------- panel a
LADDER = ["Env", "Comb5", "ZooConcClim"]
LCOL = {"Env": ENV_BLUE, "Comb5": COMB_RED, "ZooConcClim": CONC_CLIM_RED}
LLAB = {"Env": "Env", "Comb5": "+ zoo (concurrent)",
        "ZooConcClim": "+ zoo (concurrent + archive)"}


def draw_ladder(ax):
    despine(ax)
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
    xticks_targets(ax)
    ax.set_ylabel(r"$R^2_{\mathrm{OOF}}$")
    ax.set_ylim(0, 0.78)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LCOL[f])
                       for f in LADDER],
              labels=[LLAB[f] for f in LADDER], frameon=False,
              loc="upper right", fontsize=5.8, handlelength=1.1,
              handleheight=1.0, borderaxespad=0.1)


# ---------------------------------------------------------------- panel b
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
    despine(ax)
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
    ends.sort(key=lambda e: e[0])
    ymin = min(e[0] for e in ends)
    pos = []
    for k, (y, lab, c) in enumerate(ends):
        yy = max(y, (pos[-1] + 0.0145) if pos else ymin - 1)
        pos.append(yy)
        ax.text(XS[-1] + 0.3, yy, lab, fontsize=5.6, color=c, va="center")
    ax.set_xticks(XS)
    labels = [f"{lab} ({stale.loc[blk, 'mean_staleness_days']:.0f} d)"
              if blk != "conc" else f"{lab} (0 d)"
              for _, blk, lab in SCHEMES]
    ax.set_xticklabels(labels, fontsize=5.4, rotation=30, ha="right")
    ax.set_xlim(-0.5, XS[-1] + 2.6)
    ax.set_ylabel(r"$\Delta R^2_{\mathrm{OOF}}$ vs Env")
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + 0.14 * (y1 - y0))
    ytop = ax.get_ylim()[1]
    ax.text((XS[0] + XS[nf - 1]) / 2, ytop, "Reduced sampling\nfrequency",
            ha="center", va="top", fontsize=5.6, color="#52514e")
    ax.text((XS[nf] + XS[-1]) / 2, ytop,
            "Historical archives\n(no new sampling)",
            ha="center", va="top", fontsize=5.6, color="#52514e")


# ---------------------------------------------------------------- panel c
def draw_selfreq(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    h = 0.62
    ypos = np.arange(len(TARGETS))[::-1]
    for i, tg in enumerate(TARGETS):
        left = 0.0
        for z in ZOO:
            f = 100 * selfreq.loc[tg, z]
            if f <= 0:
                left += f
                continue
            ax.barh(ypos[i], f, left=left, height=h, color=ZCOL[z],
                    edgecolor="#ffffff", lw=0.5, zorder=3)
            if f >= 12:
                ax.text(left + f / 2, ypos[i], f"{f:.0f}", ha="center",
                        va="center", fontsize=5.6, color="#ffffff")
            left += f
    ax.set_yticks(ypos)
    ax.set_yticklabels([TLAB[t] for t in TARGETS], fontsize=6.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Fold-internal top-1 selection frequency (%)",
                  fontsize=6.8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ZCOL[z])
                       for z in ZOO],
              labels=[ZLAB[z] for z in ZOO], frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3,
              fontsize=5.6, handlelength=1.0, handleheight=0.9,
              columnspacing=0.9, handletextpad=0.4)


# ---------------------------------------------------------------- panel d
def draw_recovery(ax):
    despine(ax)
    w = 0.26
    for i, tg in enumerate(TARGETS):
        s = abl_sum.loc[tg]
        env = gain[(gain.target == tg) & (gain.featset == "Env")]["oof_r2"]
        top = abl_oof[abl_oof.target == tg]["oof_r2"]
        full = gain[(gain.target == tg)
                    & (gain.featset == "ZooConcClim")]["oof_r2"]
        cols = [ENV_BLUE, ZCOL[s["modal_order"]], CONC_CLIM_RED]
        for j, v in enumerate([env, top, full]):
            m = v.mean()
            lo, hi = np.percentile(v, [2.5, 97.5])
            x = i + (j - 1) * w
            ax.bar(x, m, width=w * 0.92, color=cols[j], zorder=3,
                   edgecolor="#ffffff", lw=0.5)
            ax.plot([x, x], [lo, hi], color=INK, lw=0.8, zorder=4)
            if j == 1:
                p = s["p_top1_vs_env"]
                sig = p < 0.05
                lab = (f"{stars(p)}\n{s['recovery_pct']:.0f}%" if sig
                       else stars(p))
                ax.text(x, hi + 0.012, lab, ha="center", va="bottom",
                        fontsize=5.4, color=INK if sig else "#52514e",
                        rotation=0 if sig else 90, linespacing=1.1)
    xticks_targets(ax)
    ax.set_ylabel(r"$R^2_{\mathrm{OOF}}$")
    ax.set_ylim(0, 0.78)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in
                       [ENV_BLUE, "#9a9890", CONC_CLIM_RED]],
              labels=["Env", "+ top-1 order (colour = order)",
                      "+ all 5 orders"],
              frameon=False, loc="upper right", fontsize=5.8,
              handlelength=1.1, handleheight=1.0, borderaxespad=0.1)


# ---------------------------------------------------------------- panel e
def draw_shap_heat(ax, fig):
    M = np.array([[shares.loc[tg, z] for tg in TARGETS] for z in ZOO])
    cmap = LinearSegmentedColormap.from_list(
        "wred", ["#ffffff", COMB_RED, CONC_CLIM_RED])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=25, aspect="auto")
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([TLAB[t] for t in TARGETS], rotation=25,
                       ha="right", fontsize=6.0)
    ax.set_yticks(range(len(ZOO)))
    ax.set_yticklabels([ZLAB[z] for z in ZOO], fontsize=6.0)
    for i in range(len(ZOO)):
        for j in range(len(TARGETS)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    fontsize=5.8, color="#ffffff" if v > 14 else INK)
    for j, tg in enumerate(TARGETS):
        ax.text(j, -0.75, f"{shares.loc[tg, 'zoo_share']:.0f}",
                ha="center", va="center", fontsize=5.8, color=INK)
    ax.text(-0.75, -0.75, "zoo total", ha="right", va="center",
            fontsize=5.6, color="#52514e")
    ax.tick_params(length=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5.6, length=2)
    cb.set_label("% of total mean |SHAP|", fontsize=6.0)
    cb.outline.set_linewidth(0.6)


# ---------------------------------------------------------------- panel f
def draw_layers(ax):
    despine(ax)
    w = 0.6
    for i, tg in enumerate(TARGETS):
        zs = layers.loc[tg, "zoo_share"]
        conc = zs * layers.loc[tg, "conc_share_of_zoo"] / 100
        clim = zs * layers.loc[tg, "climM_share_of_zoo"] / 100
        env = 100 - zs
        bottoms = [0, env, env + conc]
        vals = [env, conc, clim]
        cols = [ENV_BLUE, COMB_RED, CONC_CLIM_RED]
        for b, v, c in zip(bottoms, vals, cols):
            ax.bar(i, v, bottom=b, width=w, color=c, zorder=3,
                   edgecolor="#ffffff", lw=0.5)
            if v >= 9:
                ax.text(i, b + v / 2, f"{v:.0f}", ha="center", va="center",
                        fontsize=5.8,
                        color=INK if c == ENV_BLUE else "#ffffff")
    xticks_targets(ax)
    ax.set_ylabel("Share of total mean |SHAP| (%)", fontsize=7.0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in
                       [ENV_BLUE, COMB_RED, CONC_CLIM_RED]],
              labels=["Env", "Zoo, concurrent", "Zoo, archive"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14),
              ncol=3, fontsize=5.6, handlelength=1.0, handleheight=0.9,
              columnspacing=0.8, handletextpad=0.4)


# ---------------------------------------------------------------- assemble
fig, axes = plt.subplots(
    2, 3, figsize=(7.1, 5.6),
    gridspec_kw=dict(left=0.08, right=0.985, top=0.945, bottom=0.095,
                     wspace=0.42, hspace=0.62,
                     width_ratios=[1.0, 1.18, 0.95]))
(ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes
draw_ladder(ax_a)
draw_decay(ax_b)
draw_selfreq(ax_c)
draw_recovery(ax_d)
draw_shap_heat(ax_e, fig)
draw_layers(ax_f)

for ax, lab, dx in [(ax_a, "a", -0.16), (ax_b, "b", -0.13),
                    (ax_c, "c", -0.30), (ax_d, "d", -0.16),
                    (ax_e, "e", -0.13), (ax_f, "f", -0.30)]:
    ax.text(dx, 1.06, lab, transform=ax.transAxes, fontsize=11,
            fontweight="bold")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGDIR, f"Fig6_draft.{ext}"), dpi=600,
                facecolor="white")
plt.close(fig)
print("Fig6_draft written ->", FIGDIR)
