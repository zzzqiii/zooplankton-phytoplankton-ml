# -*- coding: utf-8 -*-
"""R3 comment 4.2 (Ploima distribution / gain concentration): is the
zooplankton gain concentrated in a subset of samples -- Ploima-absent
samples, one region, one season, one campaign?

Per-sample decomposition from the 20-repeat per-sample OOF predictions
(XGB, site): per-sample squared error (ln scale; Brier for eutrophic) under
Env and Comb5, averaged over repeats; improvement = err_Env - err_Comb5.
Grouped by Ploima presence / region / season / campaign; reports each group's
share of the TOTAL error reduction vs its share of samples (concentration =
reduction share >> sample share).

Outputs:
  results/tableS_gain_concentration.csv   (SI table / response-letter table)
  results/ploima_distribution_r34b.csv    (presence + distribution stats)
Requires the complete results/oof_predictions_repeats.csv.
"""
import os
import numpy as np
import pandas as pd
import config as C
import data as D

RES = C.RESULTS_DIR
op = pd.read_csv(os.path.join(RES, 'oof_predictions_repeats.csv'))
op = op[op.scheme == 'site']
df = D.load_master()
n = len(df)

plo = df['Zoo_Ploima'].values
dist_rows = [{'group': 'all', 'n': n, 'present_pct': 100 * (plo > 0).mean(),
              'median_nonzero': float(np.median(plo[plo > 0])),
              'q25': float(np.percentile(plo[plo > 0], 25)),
              'q75': float(np.percentile(plo[plo > 0], 75)),
              'max': float(plo.max())}]
print('=== Ploima distribution ===')
print(f'present (>0): {(plo > 0).sum()}/{n} = {100 * (plo > 0).mean():.1f}%')
for reg, g in df.groupby('Region'):
    p = g['Zoo_Ploima'].values
    dist_rows.append({'group': reg, 'n': len(g),
                      'present_pct': 100 * (p > 0).mean(),
                      'median_nonzero': float(np.median(p[p > 0])),
                      'q25': float(np.percentile(p[p > 0], 25)),
                      'q75': float(np.percentile(p[p > 0], 75)),
                      'max': float(p.max())})
    print(f'  {reg:18s} present {100 * (p > 0).mean():5.1f}%  '
          f'median(nonzero) {np.median(p[p > 0]):.3f}')
pd.DataFrame(dist_rows).round(4).to_csv(
    os.path.join(RES, 'ploima_distribution_r34b.csv'), index=False,
    encoding='utf-8-sig')

GROUPS = {
    'Ploima presence': np.where(plo > 0, 'present', 'absent'),
    'Region': df['Region'].values,
    'Season': df['Season_code'].values.astype(str),
    'Campaign': df['Campaign'].values,
}

out_rows = []
for tname in ['Chl', 'eutrophic', 'density']:
    sub = op[op.target == tname]
    assert sub['repeat'].nunique() == C.N_REPEATS_FINAL, \
        f'{tname}: repeats incomplete'
    piv_e = sub[sub.feature_set == 'Env'].pivot_table(
        index='row', columns='repeat', values='pred_t')
    piv_c = sub[sub.feature_set == 'Comb5'].pivot_table(
        index='row', columns='repeat', values='pred_t')
    y = sub.groupby('row')['y_t'].first().reindex(piv_e.index).values
    err_e = ((piv_e.values - y[:, None]) ** 2).mean(1)
    err_c = ((piv_c.values - y[:, None]) ** 2).mean(1)
    imp = err_e - err_c
    tot = imp.sum()
    print(f'\n=== {tname}: total error reduction {tot:+.2f} '
          f'({100 * tot / err_e.sum():+.1f}% of Env error) ===')
    rows_idx = piv_e.index.values
    for gname, gvals in GROUPS.items():
        gv = gvals[rows_idx]
        for lev in pd.unique(gv):
            m = gv == lev
            rec = {'target': tname, 'grouping': gname, 'level': str(lev),
                   'n': int(m.sum()),
                   'sample_share_pct': 100 * m.mean(),
                   'reduction_share_pct': 100 * imp[m].sum() / tot,
                   'mean_improvement': imp[m].mean(),
                   'pct_samples_improved': 100 * (imp[m] > 0).mean()}
            out_rows.append(rec)
            print(f'  {gname:16s} {str(lev):20s} n={m.sum():3d} '
                  f'({rec["sample_share_pct"]:4.1f}%)  '
                  f'reduction {rec["reduction_share_pct"]:6.1f}%  '
                  f'improved {rec["pct_samples_improved"]:5.1f}%')

out = pd.DataFrame(out_rows).round(4)
path = os.path.join(RES, 'tableS_gain_concentration.csv')
out.to_csv(path, index=False, encoding='utf-8-sig')
print(f'\n-> {path}')
