# -*- coding: utf-8 -*-
"""SI table: ORIGINAL-SCALE error metrics (R1-2a literal compliance -- 'report
RMSE, MAE, and an appropriate relative measure such as MAPE' on the original
scale). Computed per repeat from the per-sample OOF predictions
(oof_predictions_repeats.csv: XGB, site-grouped, 20 repeats, all 8 targets):

  RMSE_orig, MAE_orig, MedAE_orig, sMAPE  (back-transformed units)
  per target x {Env, Comb5}: mean [95% percentile CI] across repeats,
  paired relative change (%) with NB-corrected p.

sMAPE replaces MAPE because true zeros occur (MAPE undefined); its floor is
~2x the zero share (noted in the table footnote). Run AFTER the repeats file
has been recomputed in the aligned environment (it refuses to run if the
file is incomplete).
Output: results/tableS_origscale_errors.csv
"""
import os
import numpy as np
import pandas as pd
import config as C
from evaluate import nadeau_bengio_ttest

RES = C.RESULTS_DIR
UNITS = {'Chl': 'ug/L', 'density': '1e4 cells/L', 'S': 'species',
         'Chlorophyta': '1e4 cells/L', 'Cryptista': '1e4 cells/L',
         'Bacillariophyta': '1e4 cells/L', 'Cyanobacteriota': '1e4 cells/L'}

op = pd.read_csv(os.path.join(RES, 'oof_predictions_repeats.csv'))
op = op[op.target != 'eutrophic']
cnt = op.groupby(['target', 'feature_set'])['repeat'].nunique()
assert len(cnt) == 14 and cnt.min() == C.N_REPEATS_FINAL, \
    f'repeats file incomplete:\n{cnt}'


def inv(y, how):
    if how == 'log':
        return np.exp(y)
    if how == 'log1p':
        return np.expm1(y)
    return np.asarray(y, float)


def metrics(y, p):
    e = p - y
    return {
        'rmse_orig': float(np.sqrt(np.mean(e ** 2))),
        'mae_orig': float(np.mean(np.abs(e))),
        'medae_orig': float(np.median(np.abs(e))),
        'smape': float(np.mean(2 * np.abs(e) /
                               (np.abs(p) + np.abs(y) + 1e-12)) * 100),
    }


MET = ['rmse_orig', 'mae_orig', 'medae_orig', 'smape']
per_rep = []
for (t, fs, rep), g in op.groupby(['target', 'feature_set', 'repeat']):
    g = g.sort_values('row')
    tf = g['transform'].iloc[0] if isinstance(g['transform'].iloc[0], str) else ''
    y, p = inv(g['y_t'].values, tf), inv(g['pred_t'].values, tf)
    per_rep.append({'target': t, 'feature_set': fs, 'repeat': rep,
                    **metrics(y, p)})
pr = pd.DataFrame(per_rep)

rows = []
for t, g in pr.groupby('target'):
    zero_share = 0.0
    g0 = op[(op.target == t) & (op.feature_set == 'Env') & (op.repeat == 0)]
    tf = g0['transform'].iloc[0] if isinstance(g0['transform'].iloc[0], str) else ''
    zero_share = float((inv(g0['y_t'].values, tf) == 0).mean())
    rec = {'target': t, 'unit': UNITS[t], 'zero_share_pct': round(100 * zero_share, 1),
           'n_repeats': g['repeat'].nunique()}
    for m in MET:
        piv = g.pivot_table(index='repeat', columns='feature_set', values=m)
        for fs in ['Env', 'Comb5']:
            s = piv[fs]
            rec[f'{fs}_{m}'] = s.mean()
            rec[f'{fs}_{m}_lo'], rec[f'{fs}_{m}_hi'] = s.quantile(.025), s.quantile(.975)
        d = piv['Env'] - piv['Comb5']               # positive = improvement
        rel = 100 * d / piv['Env'].mean()
        rec[f'd_{m}_relpct'] = rel.mean()
        rec[f'd_{m}_relpct_lo'] = rel.quantile(.025)
        rec[f'd_{m}_relpct_hi'] = rel.quantile(.975)
        _, _, p = nadeau_bengio_ttest(d.values)
        rec[f'd_{m}_p_NB'] = p
    rows.append(rec)

out = pd.DataFrame(rows).round(4)
path = os.path.join(RES, 'tableS_origscale_errors.csv')
out.to_csv(path, index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250)
cols = ['target', 'unit', 'zero_share_pct'] + \
    [c for m in MET for c in (f'Env_{m}', f'Comb5_{m}', f'd_{m}_relpct', f'd_{m}_p_NB')]
print(out[cols].to_string(index=False))
print(f'\n-> {path}')
