# -*- coding: utf-8 -*-
"""SI figures from the 20-repeat per-sample OOF predictions (R1-2b).

FigS_predobs: predicted vs observed for the FIVE targets NOT shown in the
main Figure 3 (which already has density / Chl / eutrophic as panels d-f).
Style matches Fig 3 d/e exactly (variant 3): Env (blue) + Comb5 (red)
overlaid per-sample 20-repeat mean OOF predictions with marginal histograms;
R2 text = mean over the 20 repetitions [95% percentile CI] from tableS2_new,
Comb5 and Env rows side by side. XGBoost, site-grouped folds.

FigS_residuals: residual distributions (transformed scale, 20-repetition
mean prediction), Env vs Comb5, all 7 regression targets.

Requires the complete results/oof_predictions_repeats.csv.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#000000', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#000000', 'text.color': '#000000',
    'xtick.color': '#000000', 'ytick.color': '#000000',
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
    'pdf.fonttype': 42,
})
# 2026-11-20 palette decision: Env = blue, Comb5 = red (same as Fig 3 d/e)
ENV_PT, COMB_PT, OBS_HIST = '#a5b3d5', '#bd675c', '#d6d5cc'
TARGET_LABEL = {
    'Chl': 'Chl-a', 'density': 'Total phytoplankton density',
    'Cyanobacteriota': 'Cyanobacteriota', 'Chlorophyta': 'Chlorophyta',
    'Bacillariophyta': 'Bacillariophyta', 'Cryptista': 'Cryptista',
    'S': 'Species richness',
}
AXIS_LABEL = {
    'Cyanobacteriota': 'ln(x+1) cells L$^{-1}$',
    'Chlorophyta': 'ln(x+1) cells L$^{-1}$',
    'Bacillariophyta': 'ln(x+1) cells L$^{-1}$',
    'Cryptista': 'ln(x+1) cells L$^{-1}$',
    'S': 'number of taxa',
}
# targets NOT in main Fig 3 (which shows density, Chl, eutrophic)
SI_TARGETS = ['Cyanobacteriota', 'Bacillariophyta', 'Chlorophyta',
              'Cryptista', 'S']
RES_TARGETS = ['density', 'Chl', 'Cyanobacteriota', 'Bacillariophyta',
               'Chlorophyta', 'Cryptista', 'S']

rep = pd.read_csv(os.path.join(RES, 'oof_predictions_repeats.csv'))
cnt = rep.groupby(['target', 'feature_set'])['repeat'].nunique()
assert cnt.min() == C.N_REPEATS_FINAL, f'repeats file incomplete:\n{cnt}'
# per-sample mean prediction across the 20 repeats
df = (rep.groupby(['target', 'feature_set', 'row'])
         .agg(y_t=('y_t', 'first'), pred_t=('pred_t', 'mean'))
         .reset_index())

s2 = pd.read_csv(os.path.join(RES, 'tableS2_new.csv'))
XGB_SITE = s2[(s2.algo == 'XGB') & (s2.scheme == 'site')].set_index('target')


def despine(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ---------------- FigS_predobs (Fig 3 d/e style, 5 targets) ----------------
fig = plt.figure(figsize=(7.1, 5.6))
gs = fig.add_gridspec(2, 3, hspace=0.58, wspace=0.52)
LETTERS = 'abcde'

for k, t in enumerate(SI_TARGETS):
    cell = gs[k // 3, k % 3]
    inner = cell.subgridspec(2, 2, width_ratios=[5, 1.1], height_ratios=[1.1, 5],
                             hspace=0.07, wspace=0.07)
    ax = fig.add_subplot(inner[1, 0])
    axt = fig.add_subplot(inner[0, 0], sharex=ax)
    axr = fig.add_subplot(inner[1, 1], sharey=ax)
    for a in (axt, axr):
        a.axis('off')
    despine(ax)

    gC = df[(df.target == t) & (df.feature_set == 'Comb5')]
    gE = df[(df.target == t) & (df.feature_set == 'Env')]
    yC, mC = gC['y_t'].values, gC['pred_t'].values
    mE = gE['pred_t'].values
    lims = [min(yC.min(), mC.min(), mE.min()), max(yC.max(), mC.max(), mE.max())]
    pad = 0.06 * (lims[1] - lims[0])
    lims = [lims[0] - pad, lims[1] + pad]
    ax.plot(lims, lims, color='#b4b3aa', lw=0.8, ls='--', zorder=1)
    ax.scatter(yC, mE, s=7, color=ENV_PT, alpha=0.55, lw=0, zorder=3)
    ax.scatter(yC, mC, s=7, color=COMB_PT, alpha=0.60, lw=0, zorder=4)
    ax.set_xlim(lims); ax.set_ylim(lims)
    # transformation / unit definitions live in the caption (R3 consistency
    # comment); axes show transformed values
    ax.set_xlabel('Observed', fontsize=6.6)
    ax.set_ylabel('OOF predicted', fontsize=6.6)

    bins = np.linspace(lims[0], lims[1], 22)
    axt.hist(yC, bins=bins, color=OBS_HIST, edgecolor='none')
    axr.hist(mC, bins=bins, orientation='horizontal', color=COMB_PT, alpha=0.75,
             edgecolor='none')
    axr.hist(mE, bins=bins, orientation='horizontal', histtype='step',
             color=ENV_PT, lw=1.0)

    rr = XGB_SITE.loc[t]
    txt = ('+ Zoo: ' + r'$R^2_{\mathrm{OOF}}$ = '
           f"{rr['Comb5_oof_r2']:.2f} [{rr['Comb5_oof_r2_lo']:.2f}, "
           f"{rr['Comb5_oof_r2_hi']:.2f}]\nEnv: " + r'$R^2_{\mathrm{OOF}}$ = '
           f"{rr['Env_oof_r2']:.2f} [{rr['Env_oof_r2_lo']:.2f}, "
           f"{rr['Env_oof_r2_hi']:.2f}]")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va='top', fontsize=5.8)
    axt.text(0.5, 1.22, TARGET_LABEL[t], transform=axt.transAxes, ha='center',
             va='bottom', fontsize=8)
    axt.text(-0.30, 1.22, LETTERS[k], transform=axt.transAxes, fontsize=11,
             fontweight='bold')

# legend in the empty 6th cell
axleg = fig.add_subplot(gs[1, 2])
axleg.axis('off')
axleg.legend(handles=[
    Line2D([], [], color=ENV_PT, marker='o', ms=5, lw=0, label='Env (environmental only)'),
    Line2D([], [], color=COMB_PT, marker='o', ms=5, lw=0, label='+ Zoo (with zooplankton)')],
    loc='center', frameon=False, fontsize=7.5)
axleg.text(0.5, 0.26, 'XGBoost, site-grouped folds\npoint = per-sample mean of\n'
           '20 repeated-CV OOF predictions', transform=axleg.transAxes,
           ha='center', va='top', fontsize=6.4, color='#52514e')

fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.085)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_predobs.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print('FigS_predobs written (5 non-main-figure targets)')

# ---------------- FigS_residuals ----------------
fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.6))
axes = axes.ravel()
for i, t in enumerate(RES_TARGETS):
    ax = axes[i]
    despine(ax)
    for fset, col in (('Env', ENV_PT), ('Comb5', COMB_PT)):
        g = df[(df.target == t) & (df.feature_set == fset)]
        res = g['pred_t'].values - g['y_t'].values
        ax.hist(res, bins=25, histtype='step', color=col, lw=1.2,
                label='Env' if fset == 'Env' else '+ Zoo')
    ax.axvline(0, color='#c3c2b7', lw=0.7, ls=':')
    ax.set_title(TARGET_LABEL[t], fontsize=7.2, pad=3)
    if i == 0:
        ax.legend(frameon=False, fontsize=6.5, loc='upper left')
axes[-1].set_visible(False)
fig.supxlabel('Out-of-fold residual (predicted $-$ observed, transformed scale, '
              '20-repetition mean)', fontsize=8)
fig.supylabel('Count', fontsize=8)
fig.tight_layout(rect=(0.015, 0.02, 1, 1))
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_residuals.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print('FigS_residuals written')
