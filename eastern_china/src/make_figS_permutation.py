# -*- coding: utf-8 -*-
"""SI figure: permutation null distributions, merged into ONE figure
(user decision 2026-11-23). Rows = the four validation schemes, columns = the
three headline targets (total density, Chl-a, Chl-a exceedance). Histogram of
pseudo-gains under joint zooplankton permutation (B = 100), red line = observed
gain, empirical p annotated.

NOTE scheme naming: the internal key 'season' is LEAVE-ONE-CAMPAIGN-OUT
(splits by the 7 sampling campaigns, see evaluate.outer_folds), NOT a 4-season
split; it is labelled accordingly here. The full 8-target x 4-scheme summary
(incl. species richness as negative control) stays in the SI table
(phaseC_permutation_summary.csv)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#000000', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#000000', 'text.color': '#000000',
    'xtick.color': '#000000', 'ytick.color': '#000000',
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.titlesize': 8, 'axes.labelsize': 7.5, 'pdf.fonttype': 42,
})
OBS_RED, GRAY = '#bd675c', '#898781'   # observed gain follows Comb5 red

SCHEMES = [('site', 'Site-grouped folds\n(20 repeats)'),
           ('random', 'Random stratified folds\n(20 repeats)'),
           ('season', 'Leave-one-campaign-out\n(7 folds)'),
           ('region', 'Leave-one-region-out\n(2 folds)')]
TARGETS = [('density', 'Total phytoplankton density'),
           ('Chl', 'Chl-a'),
           ('eutrophic', 'Chl-a exceedance (AUC)')]

perm = pd.read_csv(os.path.join(RES, 'phaseC_permutation.csv'))
summ = pd.read_csv(os.path.join(RES, 'phaseC_permutation_summary.csv'))

fig, axes = plt.subplots(4, 3, figsize=(7.1, 7.8))
for r, (scheme, slab) in enumerate(SCHEMES):
    for c, (t, tlab) in enumerate(TARGETS):
        ax = axes[r, c]
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        null = perm[(perm.scheme == scheme) &
                    (perm.target == t)]['pseudo_gain'].values
        rr = summ[(summ.target == t) & (summ.scheme == scheme)].iloc[0]
        ax.hist(null, bins=20, color=GRAY, alpha=0.75, edgecolor='#fcfcfb',
                lw=0.4, zorder=3)
        ax.axvline(0, color='#c3c2b7', lw=0.7, ls=':', zorder=2)
        ax.axvline(rr['observed_gain'], color=OBS_RED, lw=1.6, zorder=4)
        p = rr['p_empirical']
        ptxt = (f'p = {p:.4f}' if p > 1.5 / (rr['B'] + 1)
                else f'p < {1 / (rr["B"] + 1) + 1e-9:.3f}')
        ax.text(0.97, 0.95, f'obs = {rr["observed_gain"]:+.3f}\n{ptxt}',
                transform=ax.transAxes, ha='right', va='top', fontsize=6.2,
                zorder=6,
                bbox=dict(facecolor='#ffffff', alpha=0.8, edgecolor='none',
                          pad=0.8))
        if r == 0:
            ax.set_title(tlab, fontsize=7.6, pad=4)
        if c == 0:
            ax.set_ylabel(slab + '\n\nCount', fontsize=6.8)
fig.supxlabel('Pseudo-gain under joint zooplankton permutation '
              r'($\Delta R^2_{\mathrm{OOF}}$ / $\Delta$AUC), B = 100',
              fontsize=8)
fig.tight_layout(rect=(0.005, 0.02, 1, 1))
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_permutation.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print('FigS_permutation written (4 schemes x 3 targets)')
