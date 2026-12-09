# -*- coding: utf-8 -*-
"""Revised main-text Figure 3, laid out EXACTLY like the submitted Figure 3
(panels a-f) but showing the new nested repeated-CV results, SITE-GROUPED folds
only (random / leave-season / leave-region move to the SI figure).

  (a) marginal gain from zooplankton, x = 8 targets (same order as submission),
      4 algorithms; point = mean paired delta over 20 repeats, error bar = 95%
      percentile CI; filled = NB-corrected p < 0.05, open = n.s.
  (b) XGBoost regression error, Env vs Comb5 bars +/- 95% CI: sMAPE (%,
      original units; the relative measure requested by R1-2 / R3-2).
  (c) classification metrics (AUC, PR-AUC, BalAcc, F1, MCC), Env vs Comb5
      bars +/- 95% CI with NB-corrected significance marks.
  (d, e) observed vs OOF-predicted scatter with marginal histograms, pooled
      out-of-fold points (no train/test split any more): total density, Chl-a.
  (f) observed Chl-a vs OOF-predicted P(eutrophic), quadrant counts.

Panels d/e/f have three candidate variants (user decision pending):
  1 = Comb5 only, per-sample mean OOF prediction across the 20 repeats
  2 = variant 1 + vertical per-point error bars (2.5-97.5 percentile over reps)
  3 = Env + Comb5 overlaid with transparency, no per-point error bars

Usage:
  python make_fig3_revised.py 1   -> figures/Fig3_revised_d1.{png,pdf}
  python make_fig3_revised.py 2   -> ... _d2 ...
  python make_fig3_revised.py 3   -> ... _d3 ...

Needs results/oof_predictions_repeats.csv (run_oof_predictions_repeats.py);
if absent, falls back to repeat-0 oof_predictions.csv for variants 1/3 (layout
preview only) and refuses variant 2.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import config as C
import data as D
from evaluate import nadeau_bengio_ttest

VARIANT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#000000', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#000000', 'text.color': '#000000',
    'xtick.color': '#000000', 'ytick.color': '#000000',
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'legend.fontsize': 7, 'pdf.fonttype': 42,
})
BLUE, GRAY, GRID, INK2 = '#2a78d6', '#898781', '#e1e0d9', '#000000'
GREEN, RED = '#2e7d4f', '#c23b3b'
# 2026-11-20 palette decision (图表改版方案): Env = blue, Comb5 = red
ENV_BAR, COMB_BAR = '#99b7d6', '#bd675c'    # panels b, c (bars)
ENV_PT, COMB_PT = '#a5b3d5', '#bd675c'      # panels d, e, f (scatter/hist)
OBS_HIST = '#d6d5cc'                        # marginal hist of observations
ALGO_COLOR = {'XGB': '#1f4e96', 'RF': '#64ab62', 'SVR': '#2e9aa6',
              'ElasticNet': '#8e5fa8'}
ALGO_LABEL = {'XGB': 'XGB', 'RF': 'RF', 'SVR': 'SVR / SVC',
              'ElasticNet': 'Elastic net'}
ALGOS = ['XGB', 'RF', 'SVR', 'ElasticNet']

# panel-a target order = same direction as panel b (user decision 2026-11-23),
# classification target appended last
A_ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta', 'Bacillariophyta',
           'Cyanobacteriota', 'S', 'eutrophic']
A_LABEL = {'eutrophic': 'Chl-a exceedance\n($\\Delta$AUC)', 'S': 'Species\nrichness',
           'Cyanobacteriota': 'Cyanobacteriota', 'Bacillariophyta': 'Bacillariophyta',
           'Chlorophyta': 'Chlorophyta', 'Cryptista': 'Cryptista',
           'Chl': 'Chl-a', 'density': 'Total phytoplankton\ndensity'}
# panel-b target order = submitted Figure 3b order
B_ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta', 'Bacillariophyta',
           'Cyanobacteriota', 'S']
B_LABEL = {'density': 'Total phytoplankton\ndensity', 'Chl': 'Chl-a',
           'Cryptista': 'Cryptista', 'Chlorophyta': 'Chlorophyta',
           'Bacillariophyta': 'Bacillariophyta', 'Cyanobacteriota': 'Cyanobacteriota',
           'S': 'Species richness'}

s2 = pd.read_csv(os.path.join(RES, 'tableS2_new.csv'))
s4 = pd.read_csv(os.path.join(RES, 'tableS4_new.csv'))
pc = pd.read_csv(os.path.join(RES, 'phaseC_reg.csv'))
cc = pd.read_csv(os.path.join(RES, 'phaseC_clf.csv'))

REPFILE = os.path.join(RES, 'oof_predictions_repeats.csv')
HAVE_REPS = False
if os.path.exists(REPFILE):
    op = pd.read_csv(REPFILE)
    need = {(t, f) for t in ('density', 'Chl', 'eutrophic') for f in ('Env', 'Comb5')}
    cnt = op.groupby(['target', 'feature_set'])['repeat'].nunique()
    HAVE_REPS = all(cnt.get(k, 0) == C.N_REPEATS_FINAL for k in need)
if not HAVE_REPS:
    if VARIANT == 2:
        sys.exit('variant 2 needs the completed oof_predictions_repeats.csv')
    # User decision 2026-11-20: repeat-0 OOF predictions are the adopted basis
    # for panels d/e/f (same source as FigS_predobs); R2 text still cites the
    # 20-repeat mean +/- CI from tableS2_new. If the repeats file is completed
    # later, rerunning this script upgrades the scatter automatically.
    op = pd.read_csv(os.path.join(RES, 'oof_predictions.csv'))
    op = op[op.scheme == 'site'].copy()
    op['repeat'] = 0
    print('NOTE: scatter panels use repeat-0 OOF predictions (adopted basis)')


def despine(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def nb_p(df, metric, target, flip=False):
    """NB-corrected p for the per-repeat paired delta of `metric` (XGB, site)."""
    g = df[(df.algo == 'XGB') & (df.scheme == 'site') & (df.target == target)]
    piv = g.pivot_table(index='repeat', columns='feature_set', values=metric)
    d = (piv['Env'] - piv['Comb5']) if flip else (piv['Comb5'] - piv['Env'])
    _, _, p = nadeau_bengio_ttest(d.values)
    return p


def star(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def pooled(target, fset):
    """Per-sample mean OOF prediction (and 95% range across repeats)."""
    g = op[(op.target == target) & (op.feature_set == fset)]
    gb = g.groupby('row')['pred_t']
    m = gb.mean()
    lo = gb.quantile(0.025)
    hi = gb.quantile(0.975)
    y = g.groupby('row')['y_t'].first()
    return y.values, m.values, lo.values, hi.values


# ======================================================================
fig = plt.figure(figsize=(7.1, 8.6))
gs = fig.add_gridspec(3, 6, height_ratios=[2.6, 2.4, 3.2],
                      hspace=0.62, wspace=0.75)

# ---------------- (a) gain, x = targets, 4 algorithms, site folds ------------
axa = fig.add_subplot(gs[0, :])
despine(axa)
axa.grid(axis='y', color=GRID, lw=0.5, zorder=0)
axa.set_axisbelow(True)
OFF = dict(zip(ALGOS, [-0.27, -0.09, 0.09, 0.27]))
for i, t in enumerate(A_ORDER):
    if i % 2 == 1:
        axa.add_patch(Rectangle((i - 0.5, -10), 1.0, 20, facecolor='#f4f3ef',
                                edgecolor='none', zorder=0))
    src = s4 if t == 'eutrophic' else s2
    dcol = 'd_auc' if t == 'eutrophic' else 'd_oof_r2'
    for algo in ALGOS:
        r = src[(src.target == t) & (src.scheme == 'site') & (src.algo == algo)].iloc[0]
        x = i + OFF[algo]
        col = ALGO_COLOR[algo]
        sig = r['p_NB'] < 0.05
        axa.plot([x, x], [r[f'{dcol}_lo'], r[f'{dcol}_hi']], color=col, lw=1.2,
                 solid_capstyle='round', zorder=3)
        axa.plot(x, r[dcol], 'o', ms=4.0, zorder=4,
                 mfc=col if sig else '#ffffff', mec=col, mew=1.0)
axa.axhline(0, color='#9b9a93', lw=0.8, zorder=1)
axa.set_xlim(-0.5, len(A_ORDER) - 0.5)
axa.set_xticks(range(len(A_ORDER)))
axa.set_xticklabels([A_LABEL[t] for t in A_ORDER], fontsize=6.8)
axa.set_ylim(-0.30, 0.33)
axa.set_ylabel('Marginal gain from zooplankton\n'
               r'$\Delta R^2_{\mathrm{OOF}}$ / $\Delta$AUC (+ Zoo $-$ Env)',
               fontsize=7.5)
axa.text(-0.075, 1.04, 'a', transform=axa.transAxes, fontsize=11, fontweight='bold')
handles = [Line2D([], [], color=ALGO_COLOR[a], marker='o', ms=4, lw=1.2,
                  label=ALGO_LABEL[a]) for a in ALGOS]
handles += [Line2D([], [], color=INK2, marker='o', ms=4, lw=0, mfc=INK2,
                   label='corrected p < 0.05'),
            Line2D([], [], color=INK2, marker='o', ms=4, lw=0, mfc='#ffffff',
                   mew=1.0, label='n.s.')]
axa.legend(handles=handles, ncol=6, loc='upper left', bbox_to_anchor=(0.0, 1.17),
           frameon=False, handletextpad=0.35, columnspacing=1.0)

# ---------------- (b) error-metric bars, XGB site ----------------------------
# metric choice: 'smape' (original-unit relative error, one axis for all
# targets) or 'rmse' (ln-scale, largest relative improvement; S on right axis)
B_METRIC = sys.argv[2] if len(sys.argv) > 2 else 'smape'
axb = fig.add_subplot(gs[1, 0:3])
despine(axb)
axb.grid(axis='y', color=GRID, lw=0.5, zorder=0)
axb.set_axisbelow(True)
sub = s2[(s2.algo == 'XGB') & (s2.scheme == 'site')].set_index('target')
w = 0.36

if B_METRIC == 'rmse':
    axb2 = axb.twinx()
    axb2.spines['top'].set_visible(False)
    mcol = 'rmse_t'
    for i, t in enumerate(B_ORDER):
        r = sub.loc[t]
        ax_ = axb2 if t == 'S' else axb
        for dx, fs, col in ((-w / 2, 'Env', ENV_BAR), (w / 2, 'Comb5', COMB_BAR)):
            v = r[f'{fs}_{mcol}']
            lo, hi = r[f'{fs}_{mcol}_lo'], r[f'{fs}_{mcol}_hi']
            ax_.bar(i + dx, v, width=w - 0.03, color=col, zorder=3,
                    edgecolor='#fcfcfb', lw=0.5)
            ax_.plot([i + dx, i + dx], [lo, hi], color=INK2, lw=0.9, zorder=4)
        p = nb_p(pc, mcol, t, flip=True)
        top = max(r[f'Env_{mcol}_hi'], r[f'Comb5_{mcol}_hi'])
        ytxt = top + (0.28 if t == 'S' else 0.06)
        ax_.text(i, ytxt, star(p), ha='center', va='bottom',
                 fontsize=6.2 if p >= 0.05 else 7.5, color=INK2)
    axb.set_ylim(0, 2.1)
    axb2.set_ylim(0, 8.4)
    axb.set_ylabel('RMSE (ln scale, OOF)', fontsize=7.5)
    axb2.tick_params(axis='y', labelsize=6.5, colors=INK2, pad=1)
    axb.axvline(len(B_ORDER) - 1.5, color=GRID, lw=0.7, ls=':')
else:
    mcol = 'smape_orig'
    for i, t in enumerate(B_ORDER):
        r = sub.loc[t]
        for dx, fs, col in ((-w / 2, 'Env', ENV_BAR), (w / 2, 'Comb5', COMB_BAR)):
            v = r[f'{fs}_{mcol}']
            lo, hi = r[f'{fs}_{mcol}_lo'], r[f'{fs}_{mcol}_hi']
            axb.bar(i + dx, v, width=w - 0.03, color=col, zorder=3,
                    edgecolor='#fcfcfb', lw=0.5)
            axb.plot([i + dx, i + dx], [lo, hi], color=INK2, lw=0.9, zorder=4)
        p = nb_p(pc, mcol, t, flip=True)
        rel = 100 * (r[f'Env_{mcol}'] - r[f'Comb5_{mcol}']) / r[f'Env_{mcol}']
        top = max(r[f'Env_{mcol}_hi'], r[f'Comb5_{mcol}_hi'])
        txt = star(p)
        if p < 0.05 and abs(rel) >= 0.5:   # annotate relative change if significant
            txt += f'\n$-${abs(rel):.0f}%' if rel > 0 else f'\n+{abs(rel):.0f}%'
        axb.text(i, top + 5, txt, ha='center', va='bottom',
                 fontsize=6.2, color=INK2, linespacing=1.15)
    axb.set_ylim(0, 192)
    axb.set_ylabel('sMAPE (%, original units, OOF)', fontsize=7.5)

xtl = [B_LABEL[t] for t in B_ORDER]
if B_METRIC == 'rmse':
    xtl = [l + '\n(right axis)' if t == 'S' else l
           for t, l in zip(B_ORDER, xtl)]
axb.set_xticks(range(len(B_ORDER)))
axb.set_xticklabels(xtl, fontsize=6.4,
                    rotation=28, ha='right', rotation_mode='anchor')
axb.text(-0.165, 1.05, 'b', transform=axb.transAxes, fontsize=11, fontweight='bold')
axb.legend(handles=[
    Line2D([], [], color=ENV_BAR, marker='s', ms=6, lw=0, label='Env (environmental only)'),
    Line2D([], [], color=COMB_BAR, marker='s', ms=6, lw=0, label='+ Zoo (with zooplankton)')],
    loc='upper left', bbox_to_anchor=(-0.02, 1.17), ncol=2, frameon=False,
    handletextpad=0.35, columnspacing=0.9, fontsize=6.8)
axb.text(0.995, 0.99, 'XGBoost, site-grouped folds', transform=axb.transAxes,
         ha='right', va='top', fontsize=6.6, color=INK2)

# ---------------- (c) classification metrics, XGB site -----------------------
axc = fig.add_subplot(gs[1, 3:6])
despine(axc)
axc.grid(axis='y', color=GRID, lw=0.5, zorder=0)
axc.set_axisbelow(True)
r = s4[(s4.algo == 'XGB') & (s4.scheme == 'site')].iloc[0]
METRICS = [('auc', 'AUC'), ('pr_auc', 'PR-AUC'), ('balacc', 'Bal. acc.'),
           ('f1', 'F1'), ('mcc', 'MCC')]
for k, (m, lab) in enumerate(METRICS):
    for dx, fs, col in ((-w / 2, 'Env', ENV_BAR), (w / 2, 'Comb5', COMB_BAR)):
        v = r[f'{fs}_{m}']
        lo, hi = r[f'{fs}_{m}_lo'], r[f'{fs}_{m}_hi']
        axc.bar(k + dx, v, width=w - 0.03, color=col, zorder=3,
                edgecolor='#fcfcfb', lw=0.5)
        axc.plot([k + dx, k + dx], [lo, hi], color=INK2, lw=0.9, zorder=4)
    p = nb_p(cc, m, 'eutrophic')
    top = max(r[f'Env_{m}_hi'], r[f'Comb5_{m}_hi'])
    axc.text(k, top + 0.03, star(p), ha='center', va='bottom',
             fontsize=6.2 if p >= 0.05 else 7.5, color=INK2)
axc.set_xticks(range(len(METRICS)))
axc.set_xticklabels([lab for _, lab in METRICS], fontsize=7)
axc.set_ylim(0, 1.05)
axc.set_ylabel('Score (OOF)', fontsize=7.5)
axc.text(1.0, 1.085, 'Chl-a exceedance (XGBoost, site-grouped folds)',
         transform=axc.transAxes, ha='right', va='bottom', fontsize=6.6, color=INK2)
axc.text(-0.145, 1.05, 'c', transform=axc.transAxes, fontsize=11, fontweight='bold')

# ---------------- (d, e) pooled OOF scatter with marginals -------------------
XGB_SITE = s2[(s2.algo == 'XGB') & (s2.scheme == 'site')].set_index('target')


def scatter_panel(cell, target, label_x, label_y, letter):
    inner = cell.subgridspec(2, 2, width_ratios=[5, 1.1], height_ratios=[1.1, 5],
                             hspace=0.07, wspace=0.07)
    ax = fig.add_subplot(inner[1, 0])
    axt = fig.add_subplot(inner[0, 0], sharex=ax)
    axr = fig.add_subplot(inner[1, 1], sharey=ax)
    for a in (axt, axr):
        a.axis('off')
    despine(ax)

    yC, mC, loC, hiC = pooled(target, 'Comb5')
    lims = [min(yC.min(), mC.min()), max(yC.max(), mC.max())]
    pad = 0.06 * (lims[1] - lims[0])
    lims = [lims[0] - pad, lims[1] + pad]
    ax.plot(lims, lims, color='#b4b3aa', lw=0.8, ls='--', zorder=1)

    if VARIANT == 3:
        yE, mE, _, _ = pooled(target, 'Env')
        ax.scatter(yE, mE, s=9, color=ENV_PT, alpha=0.55, lw=0, zorder=3)
        ax.scatter(yC, mC, s=9, color=COMB_PT, alpha=0.60, lw=0, zorder=4)
    else:
        if VARIANT == 2:
            ax.vlines(yC, loC, hiC, color=COMB_PT, lw=0.6, alpha=0.35, zorder=2)
        ax.scatter(yC, mC, s=9, color=COMB_PT, alpha=0.65, lw=0, zorder=4)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(label_x, fontsize=7.2)
    ax.set_ylabel(label_y, fontsize=7.2)

    bins = np.linspace(lims[0], lims[1], 22)
    axt.hist(yC, bins=bins, color=OBS_HIST, edgecolor='none')
    axr.hist(mC, bins=bins, orientation='horizontal', color=COMB_PT, alpha=0.75,
             edgecolor='none')
    if VARIANT == 3:   # Env as blue outline (filled version overlapped too much,
                       # user decision 2026-11-23)
        axr.hist(mE, bins=bins, orientation='horizontal', histtype='step',
                 color=ENV_PT, lw=1.0)

    rr = XGB_SITE.loc[target]
    txt = ('+ Zoo: ' + r'$R^2_{\mathrm{OOF}}$ = '
           f"{rr['Comb5_oof_r2']:.2f} [{rr['Comb5_oof_r2_lo']:.2f}, "
           f"{rr['Comb5_oof_r2_hi']:.2f}]")
    if VARIANT == 3:
        txt += ('\nEnv: ' + r'$R^2_{\mathrm{OOF}}$ = '
                f"{rr['Env_oof_r2']:.2f} [{rr['Env_oof_r2_lo']:.2f}, "
                f"{rr['Env_oof_r2_hi']:.2f}]")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va='top', fontsize=6.4)
    axt.set_title('', pad=1)
    axt.text(0.5, 1.18, {'density': 'Total phytoplankton density',
                         'Chl': 'Chl-a'}[target],
             transform=axt.transAxes, ha='center', va='bottom', fontsize=8)
    axt.text(-0.26, 1.18, letter, transform=axt.transAxes, fontsize=11,
             fontweight='bold')
    return ax


# transformation / unit definitions moved to the caption (R3: "distinguish
# transformed data from logarithmic axes"); axes show transformed values
axd = scatter_panel(gs[2, 0:2], 'density', 'Observed', 'OOF predicted', 'd')
if VARIANT == 3:
    axd.legend(handles=[
        Line2D([], [], color=ENV_PT, marker='o', ms=4, lw=0, label='Env'),
        Line2D([], [], color=COMB_PT, marker='o', ms=4, lw=0, label='+ Zoo')],
        loc='lower right', frameon=False, fontsize=6.0, handletextpad=0.25,
        borderaxespad=0.2, labelspacing=0.25)
axe = scatter_panel(gs[2, 2:4], 'Chl', 'Observed', 'OOF predicted', 'e')

# ---------------- (f) exceedance probability quadrants -----------------------
inner = gs[2, 4:6].subgridspec(2, 2, width_ratios=[5, 1.1], height_ratios=[1.1, 5],
                               hspace=0.07, wspace=0.07)
axf = fig.add_subplot(inner[1, 0])
axft = fig.add_subplot(inner[0, 0], sharex=axf)
axfr = fig.add_subplot(inner[1, 1], sharey=axf)
for a in (axft, axfr):
    a.axis('off')
despine(axf)

master = D.load_master()
# x axis = ln(x+1)-transformed Chl-a, SAME transform as the panel-e target,
# so panels e and f share one "Observed Chl-a" scale (2026-11-30 fix; the
# submitted version mixed ln here with ln(x+1) in panel e)
chl_ln = np.log1p(master['Chl'].values)
yE_cls = master['eutrophic'].values

_, pC, loP, hiP = pooled('eutrophic', 'Comb5')
_, pEnv, _, _ = pooled('eutrophic', 'Env')
thr_x = np.log1p(C.EUTROPHIC_CHL)
pred_pos = pC >= 0.5
obs_pos = yE_cls == 1
correct = pred_pos == obs_pos
TP = int((pred_pos & obs_pos).sum()); FP = int((pred_pos & ~obs_pos).sum())
TN = int((~pred_pos & ~obs_pos).sum()); FN = int((~pred_pos & obs_pos).sum())

# quadrant counts refer to the Comb5 classifier; Env predictions added as
# solid blue-grey points for the feature-set contrast (user decision 2026-11-23)
if VARIANT == 2:
    axf.vlines(chl_ln, loP, hiP, color=INK2, lw=0.5, alpha=0.28, zorder=2)
axf.scatter(chl_ln, pEnv, s=9, color=ENV_PT, alpha=0.55, lw=0, zorder=3)
axf.scatter(chl_ln[correct], pC[correct], s=11, facecolors='none',
            edgecolors=GREEN, lw=0.8, zorder=4)
axf.scatter(chl_ln[~correct], pC[~correct], s=11, facecolors='none',
            edgecolors=RED, lw=0.9, zorder=5)
axf.axhline(0.5, color=RED, lw=0.8, ls='--', zorder=1)
axf.axvline(thr_x, color=RED, lw=0.8, zorder=1)
axf.set_xlabel('Observed Chl-a', fontsize=7.2)
axf.set_ylabel('OOF predicted P(eutrophic)', fontsize=7.2)
axf.set_ylim(-0.04, 1.04)
xlo, xhi = axe.get_xlim()   # identical x range as panel e
axf.set_xlim(xlo, xhi)
BOX = dict(facecolor='#ffffff', alpha=0.78, edgecolor='none', pad=0.8)
axf.text(xlo + 0.10, 0.99, f'False eutrophic\n(FP = {FP})', ha='left',
         va='top', fontsize=6.0, color=RED, bbox=BOX, zorder=6)
axf.text(xhi - 0.10, 0.99, f'True eutrophic\n(TP = {TP})', ha='right',
         va='top', fontsize=6.0, color=GREEN, bbox=BOX, zorder=6)
axf.text(xlo + 0.10, 0.40, f'True non-eutrophic\n(TN = {TN})', ha='left',
         va='top', fontsize=6.0, color=GREEN, bbox=BOX, zorder=6)
axf.text(xhi - 0.10, 0.40, f'False non-\neutrophic\n(FN = {FN})', ha='right',
         va='top', fontsize=6.0, color=RED, bbox=BOX, zorder=6)
# no marginal histograms for panel f (axes are concentration vs probability);
# the freed strip above holds a compact legend
axft.legend(handles=[
    Line2D([], [], color=ENV_PT, marker='o', ms=3.6, lw=0, label='Env'),
    Line2D([], [], mfc='none', mec=GREEN, marker='o', ms=3.6, lw=0,
           label='+ Zoo correct'),
    Line2D([], [], mfc='none', mec=RED, marker='o', ms=3.6, lw=0,
           label='+ Zoo error')],
    loc='center', ncol=3, frameon=False, fontsize=5.4,
    handletextpad=0.1, columnspacing=0.45, borderaxespad=0.0)
axft.text(0.5, 1.18, 'Chl-a exceedance', transform=axft.transAxes, ha='center',
          va='bottom', fontsize=8)
axft.text(-0.26, 1.18, 'f', transform=axft.transAxes, fontsize=11,
          fontweight='bold')

fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.065)
tag = f'Fig3_revised_d{VARIANT}'
if B_METRIC != 'smape':
    tag += f'_b{B_METRIC}'
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'{tag}.{ext}'), dpi=600, facecolor='white')
plt.close(fig)
print(f'{tag} written (repeats data: {HAVE_REPS})')
