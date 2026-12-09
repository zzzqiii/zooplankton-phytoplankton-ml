# -*- coding: utf-8 -*-
"""Build the new SI tables from existing result CSVs.

Table S8: Comb6 vs Comb5 sensitivity (Phase C, XGB, 20 repeats, fold-identical
          to Tables S2/S4) -> tableS8_comb6_sensitivity.csv. Requires the
          Comb6 Phase C units (deepchem):
            python run_phaseC.py --algos XGB --sets Comb6 --schemes random site --repeats 20 --grid mid
          Falls back to Phase B (10 repeats) with a warning if Comb6 is not
          yet in phaseC_reg/clf.csv.
          + log vs log1p for total density (D3, Phase B) appended as second block.
Table S9: blocked schemes (leave-season-out / leave-region-out), all 4 algorithms,
          single deterministic split -> tableS9_blocked.csv
Table S10: leakage-free ablation, 10 repeats mean [95% CI] -> tableS10_ablation.csv
           + recovery fractions and selection frequencies printed for the text.
"""
import os, json
import numpy as np
import pandas as pd
from collections import Counter
import config as C

RES = C.RESULTS_DIR
ci = lambda s: (np.percentile(s, 2.5), np.percentile(s, 97.5))

# ------------------------------------------------ Table S8: Comb6 vs Comb5
# Preferred source: Phase C (XGB, mid grid, 20 repeats) -- fold-identical to
# Tables S2/S4, so the absolute Comb5 values match the main text. Falls back
# to Phase B (10 repeats) if the Comb6 Phase C units have not been run yet.
from evaluate import nadeau_bengio_ttest

pb = pd.read_csv(os.path.join(RES, 'phaseB_reg.csv'))
pbc = pd.read_csv(os.path.join(RES, 'phaseB_clf.csv'))
pcr = pd.read_csv(os.path.join(RES, 'phaseC_reg.csv'))
pcc = pd.read_csv(os.path.join(RES, 'phaseC_clf.csv'))


def phaseC_slice(df):
    d = df[(df.algo == 'XGB') & (df.grid == 'mid')
           & df.scheme.isin(['site', 'random'])
           & df.feature_set.isin(['Comb5', 'Comb6'])]
    return d if 'Comb6' in set(d.feature_set) else None


s8_reg, s8_clf = phaseC_slice(pcr), phaseC_slice(pcc)
if s8_reg is None or s8_clf is None:
    print('S8: WARNING - Comb6 not in Phase C yet, falling back to Phase B '
          '(10 repeats). Run on deepchem:\n'
          '  python run_phaseC.py --algos XGB --sets Comb6 '
          '--schemes random site --repeats 20 --grid mid')
    s8_reg, s8_clf, s8_src = pb, pbc, 'phaseB'
else:
    s8_src = 'phaseC'

rows = []
for df_, met in ((s8_reg, 'oof_r2'), (s8_clf, 'auc')):
    sub = df_[df_.feature_set.isin(['Comb5', 'Comb6'])]
    for (t, sch), g in sub.groupby(['target', 'scheme']):
        piv = g.pivot_table(index='repeat', columns='feature_set', values=met)
        if {'Comb5', 'Comb6'} - set(piv.columns):
            continue
        d = (piv['Comb6'] - piv['Comb5']).dropna()
        _, _, p = nadeau_bengio_ttest(d.values)
        rows.append({'target': t, 'scheme': sch, 'metric': met,
                     'n_repeats': len(d), 'source': s8_src,
                     'Comb5_mean': piv['Comb5'].mean(),
                     'Comb6_mean': piv['Comb6'].mean(),
                     'diff_mean': d.mean(), 'diff_lo': ci(d)[0],
                     'diff_hi': ci(d)[1], 'p_NB': p})
s8 = pd.DataFrame(rows).sort_values(['metric', 'target', 'scheme'])
s8.to_csv(os.path.join(RES, 'tableS8_comb6_sensitivity.csv'), index=False, encoding='utf-8-sig')
print(f'S8 ({s8_src}): {len(s8)} rows; max |diff_mean| = {s8.diff_mean.abs().max():.4f}')

# D3 block: density log vs log1p (Env & Comb5 levels)
d3 = pb[pb.target.isin(['density', 'density_log1p'])]
d3p = d3.pivot_table(index=['scheme', 'feature_set'], columns='target', values='oof_r2')
d3p.to_csv(os.path.join(RES, 'tableS8b_density_transform.csv'), encoding='utf-8-sig')
print('S8b (log vs log1p):')
print(d3p.round(3).to_string())

# ------------------------------------------------ Table S9: blocked schemes
pc = pd.read_csv(os.path.join(RES, 'phaseC_reg.csv'))
cc = pd.read_csv(os.path.join(RES, 'phaseC_clf.csv'))
b = pc[pc.scheme.isin(['season', 'region'])]
s9r = b.pivot_table(index=['target', 'scheme', 'algo'], columns='feature_set',
                    values='oof_r2').reset_index()
s9r['delta'] = s9r['Comb5'] - s9r['Env']
s9r['metric'] = 'oof_r2'
bc = cc[cc.scheme.isin(['season', 'region'])]
s9c = bc.pivot_table(index=['target', 'scheme', 'algo'], columns='feature_set',
                     values='auc').reset_index()
s9c['delta'] = s9c['Comb5'] - s9c['Env']
s9c['metric'] = 'auc'
s9 = pd.concat([s9r, s9c], ignore_index=True)[
    ['metric', 'target', 'scheme', 'algo', 'Env', 'Comb5', 'delta']]
s9.to_csv(os.path.join(RES, 'tableS9_blocked.csv'), index=False, encoding='utf-8-sig')
print(f'S9: {len(s9)} rows')

# ------------------------------------------------ Table S10: ablation
ar = pd.read_csv(os.path.join(RES, 'phaseC_ablation_reg.csv'))
ac = pd.read_csv(os.path.join(RES, 'phaseC_ablation_clf.csv'))
rows = []
for df_, met in ((ar, 'oof_r2'), (ac, 'auc')):
    for (t, sch, cfg), g in df_.groupby(['target', 'scheme', 'config']):
        v = g[met].astype(float)
        rows.append({'target': t, 'scheme': sch, 'config': cfg, 'metric': met,
                     'mean': v.mean(), 'lo': ci(v)[0], 'hi': ci(v)[1], 'n_rep': len(v)})
s10 = pd.DataFrame(rows)
s10.to_csv(os.path.join(RES, 'tableS10_ablation.csv'), index=False, encoding='utf-8-sig')

# recovery fractions + selection frequency (unrounded, for the text)
print('\nrecovery fractions (config-Env)/(Comb5-Env):')
for (t, sch), g in s10.groupby(['target', 'scheme']):
    m = g.set_index('config')['mean']
    base, full = m['Env'], m['Comb5']
    for cfg in ('EnvTop1', 'EnvPloima'):
        rec = (m[cfg] - base) / (full - base) * 100
        print(f'  {t}/{sch} {cfg}: {m[cfg]:.4f} vs Comb5 {full:.4f}, Env {base:.4f} -> {rec:.1f}%')
print('\nselection frequency:')
for df_ in (ar, ac):
    for (t, sch), g in df_[df_.config == 'EnvTop1'].groupby(['target', 'scheme']):
        cnt = Counter()
        for s_ in g['selected_top1'].dropna():
            for x in json.loads(s_):
                cnt[x] += 1
        tot = sum(cnt.values())
        print(f'  {t}/{sch}: ' + ', '.join(f'{k.replace("Zoo_","")} {v}/{tot}'
                                           for k, v in cnt.most_common()))
