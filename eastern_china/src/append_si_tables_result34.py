# -*- coding: utf-8 -*-
"""Append the Result-3/4 SI tables (ablation + SHAP) to the existing
revision2026/manuscript/SI_tables_Result2.docx (opens and appends, so any
manual edits to the Result-2 part survive).

Tables appended:
  * Table S10a  ablation performance (Env / Env+top-1 / Env+Ploima / Env+all 5)
  * Table S10b  top-1 selection frequency per target
  * Table S6    full-data SHAP attribution shares (feature x target)
  * Table S_shap_params  hyperparameters of the descriptive full-data models
  * Table S8    sensitivity to including total zooplankton biomass (R3-5b)
Working labels; final numbering at SI assembly.
"""
import os, json
import numpy as np
import pandas as pd
from collections import Counter
from docx import Document
from docx.shared import Pt
import config as C

RES = C.RESULTS_DIR
DOCX = os.path.join(os.path.dirname(C.ROOT), 'manuscript',
                    'SI_tables_Result2.docx')

TARGET_ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta',
                'Bacillariophyta', 'Cyanobacteriota', 'S', 'eutrophic']
TARGET_LABEL = {'density': 'Total phytoplankton density', 'Chl': 'Chl-a',
                'Cryptista': 'Cryptista', 'Chlorophyta': 'Chlorophyta',
                'Bacillariophyta': 'Bacillariophyta',
                'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Species richness',
                'eutrophic': 'Chl-a exceedance'}
TARGET_SHORT = {'density': 'Density', 'Chl': 'Chl-a', 'Cryptista': 'Crypt.',
                'Chlorophyta': 'Chloro.', 'Bacillariophyta': 'Bacill.',
                'Cyanobacteriota': 'Cyano.', 'S': 'Richness',
                'eutrophic': 'Exceed.'}
ZOO_ORDER = ['Zoo_Ploima', 'Zoo_Anomopoda', 'Zoo_Cyclopoida',
             'Zoo_Calanoida', 'Zoo_Ctenopoda']
ENV_FEATS = ['TN', 'TP', 'TN/TP', 'DO', 'pH', 'Turbidity', 'WaterTemp',
             'Latitude', 'Longitude', 'Season_code']
FEAT_LABEL = {'WaterTemp': 'Water temperature', 'Season_code': 'Season',
              'TN/TP': 'TN/TP ratio'}
CFG_LABEL = {'Env': 'Env', 'EnvTop1': 'Env + top-1 (fold-selected)',
             'EnvPloima': 'Env + Ploima (fixed)', 'Comb5': 'Env + all 5'}

doc = Document(DOCX)


def caption(label, text):
    p = doc.add_paragraph()
    r = p.add_run(label + '.')
    r.bold = True
    p.add_run(' ' + text)


def table(header, rows, font=7):
    tb = doc.add_table(rows=1, cols=len(header))
    tb.style = 'Table Grid'
    for j, h in enumerate(header):
        tb.rows[0].cells[j].text = str(h)
    for row in rows:
        cells = tb.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = str(v)
    for i, r_ in enumerate(tb.rows):
        for c_ in r_.cells:
            for par in c_.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(font)
                    if i == 0:
                        run.bold = True
    doc.add_paragraph()


doc.add_page_break()
doc.add_heading('Supporting Information tables — ablation and SHAP '
                '(China dataset, Results 3 and 4)', level=1)
doc.add_paragraph('Working table labels; final numbering assigned at SI '
                  'assembly. Same conventions as the Results-2 tables: all '
                  'values are nested-CV pooled OOF estimates unless stated '
                  'otherwise, reported as mean [2.5th–97.5th percentile '
                  'interval] over the 20 repetitions.')

# =============================================================== Table S10a
s10 = pd.read_csv(os.path.join(RES, 'tableS10_ablation.csv'))
s10 = s10[s10.scheme == 'site']

caption('Table S10a', 'Fold-internal ablation (XGBoost, site-grouped folds, '
        '20 repetitions × 5 folds): out-of-fold performance of the '
        'environmental model (Env), the environmental model plus the single '
        'zooplankton order top-ranked by SHAP within each outer training '
        'fold (Env + top-1, Methods 2.4), the environmental model plus '
        'Ploima as a fixed a-priori choice (Env + Ploima), and the full '
        'combined set (Env + all 5). Metric: R²_OOF for the regression '
        'targets, AUC for Chl-a exceedance. Recovery (%) = 100 × (top-1 − '
        'Env) / (all 5 − Env), computed from unrounded means; not given for '
        'species richness, whose full-set gain is itself not significant '
        '(negative control, Table S_perm). Env and Env + all 5 are computed '
        'on folds identical to those of Figure 3 and Table S2. Shown in '
        'Figure 4.')
rows = []
for t in TARGET_ORDER:
    g = s10[s10.target == t]
    if not len(g):
        continue
    vals = {r['config']: r for _, r in g.iterrows()}
    met = 'AUC' if t == 'eutrophic' else 'R²_OOF'
    gain_full = vals['Comb5']['mean'] - vals['Env']['mean']
    if t == 'S':
        rec = 'n.s.'
    else:
        rec = f"{100 * (vals['EnvTop1']['mean'] - vals['Env']['mean']) / gain_full:.0f}"
    row = [TARGET_LABEL[t], met]
    for cfg in ['Env', 'EnvTop1', 'EnvPloima', 'Comb5']:
        r = vals[cfg]
        row.append(f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
    row.append(rec)
    rows.append(row)
table(['Target', 'Metric', 'Env', 'Env + top-1 (fold-selected)',
       'Env + Ploima (fixed)', 'Env + all 5', 'Recovery (%)'], rows)

# =============================================================== Table S10b
ar = pd.read_csv(os.path.join(RES, 'phaseC_ablation_reg.csv'))
ac = pd.read_csv(os.path.join(RES, 'phaseC_ablation_clf.csv'))
for d in (ar, ac):
    d.query("scheme == 'site'", inplace=True)


def freq(target):
    d = ac if target == 'eutrophic' else ar
    g = d[(d.target == target) & (d.config == 'EnvTop1')]
    cnt = Counter()
    for s in g['selected_top1'].dropna():
        if s:
            for x in json.loads(s):
                cnt[x] += 1
    return cnt


caption('Table S10b', 'Selection frequency of the top-ranked zooplankton '
        'order across the 100 site-grouped outer training folds (20 '
        'repetitions × 5 folds). Within each outer training fold the '
        'combined XGBoost model was tuned and fitted and the five orders '
        'were ranked by their mean absolute SHAP value computed on the '
        'training fold only; the table gives the percentage of folds in '
        'which each order ranked first (Fig. 4a).')
rows = []
for t in TARGET_ORDER:
    cnt = freq(t)
    tot = sum(cnt.values())
    if not tot:
        continue
    rows.append([TARGET_LABEL[t]]
                + [f'{100 * cnt.get(z, 0) / tot:.0f}' for z in ZOO_ORDER])
table(['Target'] + [z.replace('Zoo_', '') for z in ZOO_ORDER], rows)

# ================================================================= Table S6
si = pd.read_csv(os.path.join(RES, 'final_shap_importance.csv'))

caption('Table S6', 'SHAP attribution of the descriptive full-data combined '
        'XGBoost models (Methods 2.5; model hyperparameters in Table '
        'S_shap_params): share of the total mean absolute SHAP value (%) '
        'attributed to each feature, per target. The sign in parentheses is '
        'the direction of the association between the feature value and its '
        'SHAP value (Spearman correlation; + = higher feature values raise '
        'the prediction). Shares describe how the fitted models distribute '
        'attribution among correlated features and are not measures of '
        'out-of-sample predictive contribution, which is quantified in '
        'Tables S2, S4 and S10. SHAP values are on the model scale '
        '(ln-transformed targets; log-odds for the classifier).')
feats = ENV_FEATS + ZOO_ORDER
have_t = [t for t in TARGET_ORDER if t in set(si.target)]
rows = []
for f in feats:
    row = [FEAT_LABEL.get(f, f.replace('Zoo_', 'Zoo: '))]
    for t in have_t:
        g = si[(si.target == t) & (si.feature == f)]
        if not len(g):
            row.append('—')
            continue
        r = g.iloc[0]
        sign = '+' if r['dir_corr'] >= 0 else '−'
        row.append(f"{r['pct_share']:.1f} ({sign})")
    rows.append(row)
zrow = ['Zooplankton total (%)']
erow = ['Environmental total (%)']
for t in have_t:
    g = si[si.target == t]
    zrow.append(f"{g[g.group == 'zoo']['pct_share'].sum():.1f}")
    erow.append(f"{g[g.group == 'env']['pct_share'].sum():.1f}")
rows += [erow, zrow]
table(['Feature'] + [TARGET_SHORT[t] for t in have_t], rows)

# ====================================================== Table S_shap_params
with open(os.path.join(RES, 'tableS_shap_params_caption.txt'),
          encoding='utf-8') as fh:
    cap = fh.read().strip()
assert cap.startswith('Table S_shap_params.')
caption('Table S_shap_params', cap.split('.', 1)[1].strip())
sp = pd.read_csv(os.path.join(RES, 'tableS_shap_params.csv'))
rows = [list(r) for _, r in sp.iterrows()]
table(list(sp.columns), rows)

# ================================================================= Table S8
s8 = pd.read_csv(os.path.join(RES, 'tableS8_comb6_sensitivity.csv'))
s8 = s8[s8.target != 'density_log1p']
s8_src = s8['source'].iloc[0] if 'source' in s8.columns else 'phaseB'
s8_nrep = int(s8['n_repeats'].iloc[0]) if 'n_repeats' in s8.columns else 10

if s8_src == 'phaseC':
    run_note = (f'Paired difference = Comb6 − Comb5 on identical folds, mean '
                f'[95% percentile interval] over the {s8_nrep} repetitions, '
                'with the NB-corrected paired p; folds are identical to those '
                'of Tables S2 and S4, so the Comb5 values match those tables '
                'exactly. ')
else:
    print('S8 caption: WARNING - still Phase-B numbers; rerun '
          'run_phaseC.py --sets Comb6 on deepchem, then make_si_tables.py, '
          'then rebuild this docx from the backup.')
    run_note = (f'Paired difference = Comb6 − Comb5 on identical folds, mean '
                f'[95% percentile interval] over {s8_nrep} repetitions of the '
                'same nested 5-fold CV (exploratory run; absolute values '
                'differ marginally from the 20-repetition values of Tables '
                'S2 and S4). ')

caption('Table S8', 'Sensitivity of the combined-model performance to '
        'including total zooplankton biomass as an additional feature '
        '(XGBoost; Comb6 = the five orders plus their total, the '
        'configuration of the original submission; Comb5 = the five orders '
        'only, used throughout the revised manuscript). ' + run_note +
        'Because the total is the (near-exact) sum of the order-level '
        'biomasses, it adds no information for seven of the eight targets '
        '(|difference| < 0.01); the exception is Cryptista, where the '
        'aggregate carries a small additional signal. It was removed as a '
        'feature to avoid an exact redundancy among the predictors.')
rows = []
for t in TARGET_ORDER:
    for sch, sl in (('site', 'Site-grouped'), ('random', 'Random stratified')):
        g = s8[(s8.target == t) & (s8.scheme == sch)]
        if not len(g):
            continue
        r = g.iloc[0]
        met = 'AUC' if r['metric'] == 'auc' else 'R²_OOF'
        p = r['p_NB'] if 'p_NB' in s8.columns else np.nan
        ptxt = '—' if pd.isna(p) else ('< 0.001' if p < 0.001 else f'{p:.3f}')
        rows.append([TARGET_LABEL[t], sl, met,
                     f"{r['Comb5_mean']:.3f}", f"{r['Comb6_mean']:.3f}",
                     f"{r['diff_mean']:+.3f} [{r['diff_lo']:+.3f}, "
                     f"{r['diff_hi']:+.3f}]", ptxt])
table(['Target', 'Validation scheme', 'Metric', 'Comb5 (five orders)',
       'Comb6 (+ total biomass)', 'Difference (Comb6 − Comb5)', 'p (NB)'],
      rows)

doc.save(DOCX)
print('appended Result-3/4 tables ->', DOCX)
