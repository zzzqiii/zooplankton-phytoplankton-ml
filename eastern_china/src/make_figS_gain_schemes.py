# -*- coding: utf-8 -*-
"""SI figure: zooplankton gain under the secondary validation schemes that
moved out of the revised main Figure 3 (which now shows site-grouped folds
only): (a) random stratified folds (20 repeats, 95% CI + NB-corrected
significance), (b) leave-one-campaign-out, (c) leave-one-region-out (both
deterministic single runs -> point estimates only). Same layout as Fig 3a:
x = 8 targets (submission order), 4 algorithms.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import config as C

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
INK2 = '#000000'
ALGO_COLOR = {'XGB': '#1f4e96', 'RF': '#64ab62', 'SVR': '#2e9aa6',
              'ElasticNet': '#8e5fa8'}
ALGO_LABEL = {'XGB': 'XGB', 'RF': 'RF', 'SVR': 'SVR / SVC',
              'ElasticNet': 'Elastic net'}
ALGOS = ['XGB', 'RF', 'SVR', 'ElasticNet']
A_ORDER = ['eutrophic', 'S', 'Cyanobacteriota', 'Bacillariophyta',
           'Chlorophyta', 'Cryptista', 'Chl', 'density']
A_LABEL = {'eutrophic': 'Chl-a exceedance\n($\\Delta$AUC)', 'S': 'Species\nrichness',
           'Cyanobacteriota': 'Cyanobacteriota', 'Bacillariophyta': 'Bacillariophyta',
           'Chlorophyta': 'Chlorophyta', 'Cryptista': 'Cryptista',
           'Chl': 'Chl-a', 'density': 'Total phytoplankton\ndensity'}

s2 = pd.read_csv(os.path.join(RES, 'tableS2_new.csv'))
s4 = pd.read_csv(os.path.join(RES, 'tableS4_new.csv'))
pc = pd.read_csv(os.path.join(RES, 'phaseC_reg.csv'))
cc = pd.read_csv(os.path.join(RES, 'phaseC_clf.csv'))

OFF = dict(zip(ALGOS, [-0.27, -0.09, 0.09, 0.27]))
YMIN, YMAX = -0.48, 0.45
PANELS = [('random', 'a', 'Random stratified folds (20 repeats, 95% CI)'),
          ('season', 'b', 'Leave-one-campaign-out (7 deterministic folds)'),
          ('region', 'c', 'Leave-one-region-out (2 deterministic folds)')]

fig, axes = plt.subplots(3, 1, figsize=(7.1, 8.6), sharex=True)
fig.subplots_adjust(left=0.105, right=0.985, top=0.93, bottom=0.075, hspace=0.18)

for ax, (scheme, letter, title) in zip(axes, PANELS):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#e1e0d9', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for i, t in enumerate(A_ORDER):
        if i % 2 == 1:
            ax.add_patch(Rectangle((i - 0.5, -10), 1.0, 20, facecolor='#f4f3ef',
                                   edgecolor='none', zorder=0))
        for algo in ALGOS:
            x = i + OFF[algo]
            col = ALGO_COLOR[algo]
            if scheme == 'random':
                src = s4 if t == 'eutrophic' else s2
                dcol = 'd_auc' if t == 'eutrophic' else 'd_oof_r2'
                r = src[(src.target == t) & (src.scheme == 'random') &
                        (src.algo == algo)].iloc[0]
                sig = r['p_NB'] < 0.05
                ax.plot([x, x], [r[f'{dcol}_lo'], r[f'{dcol}_hi']], color=col,
                        lw=1.2, solid_capstyle='round', zorder=3)
                ax.plot(x, r[dcol], 'o', ms=4.0, zorder=4,
                        mfc=col if sig else '#ffffff', mec=col, mew=1.0)
            else:
                df_, met = (cc, 'auc') if t == 'eutrophic' else (pc, 'oof_r2')
                g = df_[(df_.scheme == scheme) & (df_.algo == algo) &
                        (df_.target == t)]
                if not len(g):
                    continue
                d = (g[g.feature_set == 'Comb5'][met].iloc[0] -
                     g[g.feature_set == 'Env'][met].iloc[0])
                if d > YMAX:        # off-scale: clipped triangle + value
                    ax.plot(x, YMAX - 0.012, '^', ms=4.0, zorder=4, mfc='#ffffff',
                            mec=col, mew=1.0)
                    ax.text(x, YMAX - 0.045, f'{d:+.1f}', ha='center', va='top',
                            fontsize=5.2, color=col, rotation=90)
                elif d < YMIN:
                    ax.plot(x, YMIN + 0.012, 'v', ms=4.0, zorder=4, mfc='#ffffff',
                            mec=col, mew=1.0)
                    ax.text(x, YMIN + 0.045, f'{d:+.1f}', ha='center', va='bottom',
                            fontsize=5.2, color=col, rotation=90)
                else:
                    ax.plot(x, d, 'D', ms=3.6, zorder=4, color=col)
    ax.axhline(0, color='#9b9a93', lw=0.8, zorder=1)
    ax.set_xlim(-0.5, len(A_ORDER) - 0.5)
    ax.set_ylim(YMIN, YMAX)
    ax.set_ylabel(r'$\Delta R^2_{\mathrm{OOF}}$ / $\Delta$AUC'
                  '\n(+ Zoo $-$ Env)', fontsize=7.5)
    ax.set_title(title, fontsize=7.5, loc='right', color=INK2, pad=3)
    ax.text(-0.085, 1.02, letter, transform=ax.transAxes, fontsize=11,
            fontweight='bold')

axes[-1].set_xticks(range(len(A_ORDER)))
axes[-1].set_xticklabels([A_LABEL[t] for t in A_ORDER], fontsize=6.8)
handles = [Line2D([], [], color=ALGO_COLOR[a], marker='o', ms=4, lw=1.2,
                  label=ALGO_LABEL[a]) for a in ALGOS]
handles += [Line2D([], [], color=INK2, marker='o', ms=4, lw=0, mfc=INK2,
                   label='corrected p < 0.05'),
            Line2D([], [], color=INK2, marker='o', ms=4, lw=0, mfc='#ffffff',
                   mew=1.0, label='n.s.'),
            Line2D([], [], color=INK2, marker='D', ms=3.6, lw=0,
                   label='point estimate (blocked)'),
            Line2D([], [], color=INK2, marker='v', ms=4.0, lw=0, mfc='#ffffff',
                   mew=1.0, label='off-scale (value shown)')]
fig.legend(handles=handles, ncol=4, loc='upper center',
           bbox_to_anchor=(0.5, 0.995), frameon=False, handletextpad=0.35,
           columnspacing=1.2, fontsize=6.6)

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_gain_schemes.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print('FigS_gain_schemes written')
