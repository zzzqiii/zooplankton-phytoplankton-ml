# -*- coding: utf-8 -*-
"""Assemble all Result-2 SI tables into one Word document:
revision2026/manuscript/SI_tables_Result2.docx

Addresses reviewer comments:
  * R1-2 / comment 2: original-scale RMSE/MAE/(MedAE)/sMAPE with units and
    explicit zero-value handling;
  * comment 9: absolute vs relative changes clearly labelled, formulas given,
    computed from unrounded values, consistent precision;
  * comment 10: all five classification metrics for every algorithm and
    feature set, labelled as pooled OOF;
  * comment 12: exact specification of the classification estimators labelled
    'SVR' and 'ElasticNet' (penalties, solvers, probability calibration), and
    the C (classification) vs alpha (regression) parameterization;
  * R3-2: hyperparameter search ranges (nested tuning), permutation nulls,
    blocked-scheme absolute performance.
Table numbers are working labels (S2, S4a, ...), to be renumbered at assembly.
"""
import os
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt
from docx.enum.section import WD_ORIENT
import config as C

RES = C.RESULTS_DIR
OUTDIR = os.path.join(os.path.dirname(C.ROOT), 'manuscript')
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, 'SI_tables_Result2.docx')

SCHEME_LABEL = {'site': 'Site-grouped', 'random': 'Random stratified',
                'season': 'Leave-one-campaign-out', 'region': 'Leave-one-region-out'}
SCHEME_ORDER = ['site', 'random', 'season', 'region']
TARGET_ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta',
                'Bacillariophyta', 'Cyanobacteriota', 'S']
TARGET_LABEL = {'density': 'Total phytoplankton density', 'Chl': 'Chl-a',
                'Cryptista': 'Cryptista', 'Chlorophyta': 'Chlorophyta',
                'Bacillariophyta': 'Bacillariophyta',
                'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Species richness',
                'eutrophic': 'Chl-a exceedance'}
ALGO_ORDER = ['XGB', 'RF', 'SVR', 'ElasticNet']
ALGO_LABEL_REG = {'XGB': 'XGBoost', 'RF': 'Random forest', 'SVR': 'SVR',
                  'ElasticNet': 'Elastic net'}
ALGO_LABEL_CLF = {'XGB': 'XGBoost', 'RF': 'Random forest', 'SVR': 'SVC',
                  'ElasticNet': 'Penalized logistic'}


def fmt(v, dec=3):
    return '—' if pd.isna(v) else f'{v:.{dec}f}'


def ci(r, col, nrep, dec=3):
    v = r[col]
    if pd.isna(v):
        return '—'
    if nrep <= 1 or pd.isna(r.get(f'{col}_lo', np.nan)):
        return f'{v:.{dec}f}'
    return f'{v:.{dec}f} [{r[col + "_lo"]:.{dec}f}, {r[col + "_hi"]:.{dec}f}]'


def pfmt(p):
    if pd.isna(p):
        return '—'
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


# ---------------------------------------------------------------- document
doc = Document()
doc.styles['Normal'].font.name = 'Arial'
doc.styles['Normal'].font.size = Pt(9)
sec = doc.sections[0]           # landscape for the wide tables
sec.orient = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width


def caption(label, text):
    p = doc.add_paragraph()
    r = p.add_run(label + '.')
    r.bold = True
    p.add_run(' ' + text)


def bullet(text):
    doc.add_paragraph(text, style='List Bullet')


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


doc.add_heading('Supporting Information tables — model evaluation '
                '(China dataset, Results 2)', level=1)
doc.add_paragraph('Working table labels; final numbering assigned at SI '
                  'assembly. All values are computed from unrounded results '
                  'and reported to 3 decimals (scores / absolute '
                  'differences) or 2 decimals (percentages).')

doc.add_heading('Definitions and formulas', level=2)
bullet('R²_OOF: coefficient of determination on the pooled out-of-fold (OOF) '
       'predictions of one repetition of the outer cross-validation (every '
       'one of the 243 site-visits is predicted exactly once per repetition '
       'by a model that never saw it, nor its site, during training or '
       'tuning). For the two repeated schemes (site-grouped and random '
       'stratified, 5 folds × 20 repetitions) tables report the mean over '
       'the 20 repetitions with the 2.5th–97.5th percentile interval in '
       'brackets. The two blocked schemes (leave-one-campaign-out over the '
       'seven sampling campaigns; leave-one-region-out over the two regions) '
       'are deterministic and yield a single value (no interval, no test). '
       'AUC and the other classification metrics are defined analogously on '
       'pooled OOF predicted probabilities. No separate hold-out test set is '
       'used; all reported metrics are nested-CV OOF values.')
bullet('ΔR²_OOF (absolute difference) = R²_OOF(environmental + zooplankton) '
       '− R²_OOF(environmental only), computed within each repetition on '
       'identical outer folds (paired design); ΔAUC analogous. These are '
       'absolute differences in the metric, not percentages.')
bullet('Relative change (%) = 100 × (M_Env − M_Env+Zoo) / M_Env for an error '
       'metric M (RMSE, MAE, MedAE, sMAPE), computed per repetition from '
       'unrounded values; positive = error reduction from adding '
       'zooplankton.')
bullet('p (NB): two-sided paired t-test on the per-repetition differences '
       'with the Nadeau–Bengio variance correction for repeated '
       'cross-validation, t = mean(d) / sqrt(var(d) · (1/J + n_test/n_train)) '
       'with J = 20 repetitions and n_test/n_train = 0.25. Not applicable to '
       'the deterministic blocked schemes (shown as —).')
bullet('Transformations: natural logarithm (ln) throughout. Total '
       'phytoplankton density: ln(x) (strictly positive); Chl-a and the four '
       'phyla: ln(x + 1), where adding 1 before the logarithm handles true '
       'zero observations; species richness: untransformed counts. '
       'RMSE_ln is the RMSE of these ln-transformed values (unitless '
       'ln-differences). Chl-a exceedance: binary indicator Chl-a ≥ 10 µg '
       'L⁻¹ (38 of 243 site-visits).')
bullet('Original-scale errors (Table S_origscale): OOF predictions were '
       'back-transformed to original units before computing RMSE, MAE, '
       'MedAE and sMAPE = 100 × mean( 2·|ŷ − y| / (|ŷ| + |y|) ). MAPE is '
       'undefined for zero observations and was replaced by sMAPE; a '
       'true-zero observation contributes 200% to sMAPE regardless of the '
       'prediction, so sMAPE has a floor of approximately 2 × (share of '
       'zero observations), which is tabulated alongside.')

# ================================================================ Table S2
caption('Table S2', 'Regression performance for every algorithm, feature set '
        'and validation scheme (nested CV, pooled OOF). R²_OOF is shown for '
        'both feature sets, the paired absolute difference ΔR²_OOF, the '
        'NB-corrected p, and the RMSE on the ln scale. Mean [95% percentile '
        'interval] over 20 repetitions for the repeated schemes; single '
        'deterministic values for the blocked schemes.')
s2 = pd.read_csv(os.path.join(RES, 'tableS2_new.csv'))
rows = []
for sch in SCHEME_ORDER:
    for t in TARGET_ORDER:
        for a in ALGO_ORDER:
            g = s2[(s2.scheme == sch) & (s2.target == t) & (s2.algo == a)]
            if not len(g):
                continue
            r = g.iloc[0]
            n = int(r['n_repeats'])
            rows.append([TARGET_LABEL[t], SCHEME_LABEL[sch], ALGO_LABEL_REG[a],
                         ci(r, 'Env_oof_r2', n), ci(r, 'Comb5_oof_r2', n),
                         ci(r, 'd_oof_r2', n), pfmt(r['p_NB']) if n > 1 else '—',
                         ci(r, 'Env_rmse_t', n), ci(r, 'Comb5_rmse_t', n)])
table(['Target', 'Validation scheme', 'Algorithm', 'R²_OOF (Env)',
       'R²_OOF (Env + Zoo)', 'ΔR²_OOF (absolute)', 'p (NB)',
       'RMSE_ln (Env)', 'RMSE_ln (Env + Zoo)'], rows)

# ================================================================ Table S4
caption('Table S4a', 'Classification performance for Chl-a exceedance: all '
        'five metrics (AUC, PR-AUC, balanced accuracy, F1, MCC) for every '
        'algorithm, feature set and validation scheme. All values are pooled '
        'OOF from nested CV (threshold 0.5 for the thresholded metrics). '
        '"SVC" and "Penalized logistic" are the classification counterparts '
        'of the regression SVR / elastic net (full specification in Table '
        'S_estimators).')
s4 = pd.read_csv(os.path.join(RES, 'tableS4_new.csv'))
rows = []
for sch in SCHEME_ORDER:
    for a in ALGO_ORDER:
        g = s4[(s4.scheme == sch) & (s4.algo == a)]
        if not len(g):
            continue
        r = g.iloc[0]
        n = int(r['n_repeats'])
        for fs, fl in (('Env', 'Env'), ('Comb5', 'Env + Zoo')):
            rows.append([SCHEME_LABEL[sch], ALGO_LABEL_CLF[a], fl,
                         ci(r, f'{fs}_auc', n), ci(r, f'{fs}_pr_auc', n),
                         ci(r, f'{fs}_balacc', n), ci(r, f'{fs}_f1', n),
                         ci(r, f'{fs}_mcc', n)])
table(['Validation scheme', 'Algorithm', 'Features', 'AUC', 'PR-AUC',
       'Balanced accuracy', 'F1', 'MCC'], rows)

caption('Table S4b', 'Paired AUC difference (absolute, Env + Zoo − Env) with '
        'NB-corrected p for the repeated schemes.')
rows = []
for sch in SCHEME_ORDER:
    for a in ALGO_ORDER:
        g = s4[(s4.scheme == sch) & (s4.algo == a)]
        if not len(g):
            continue
        r = g.iloc[0]
        n = int(r['n_repeats'])
        rows.append([SCHEME_LABEL[sch], ALGO_LABEL_CLF[a], ci(r, 'd_auc', n),
                     pfmt(r['p_NB']) if n > 1 else '—'])
table(['Validation scheme', 'Algorithm', 'ΔAUC (absolute)', 'p (NB)'], rows)

# ======================================================= Table S_origscale
caption('Table S_origscale', 'Errors on the original measurement scale '
        '(XGBoost, site-grouped folds, 20 repetitions): OOF predictions '
        'back-transformed to original units before computing RMSE, MAE, '
        'MedAE and sMAPE. Relative change = 100 × (Env − Env+Zoo)/Env, '
        'positive = error reduction; computed per repetition from unrounded '
        'values. The zero-observation share bounds sMAPE from below '
        '(floor ≈ 2 × zero share); sMAPE is reported instead of MAPE, which '
        'is undefined at zero observations.')
so = pd.read_csv(os.path.join(RES, 'tableS_origscale_errors.csv'))
METRICS_O = [('rmse_orig', 'RMSE'), ('mae_orig', 'MAE'),
             ('medae_orig', 'MedAE'), ('smape', 'sMAPE (%)')]
rows = []
for t in TARGET_ORDER:
    g = so[so.target == t]
    if not len(g):
        continue
    r = g.iloc[0]
    n = int(r['n_repeats'])
    for m, ml in METRICS_O:
        unit = '%' if m == 'smape' else r['unit']
        rows.append([TARGET_LABEL[t], unit, f"{r['zero_share_pct']:.1f}", ml,
                     ci(r, f'Env_{m}', n, 2), ci(r, f'Comb5_{m}', n, 2),
                     ci(r, f'd_{m}_relpct', n, 2), pfmt(r[f'd_{m}_p_NB'])])
table(['Target', 'Unit', 'Zero obs. (%)', 'Metric', 'Env', 'Env + Zoo',
       'Relative change (%)', 'p (NB)'], rows)

# ============================================================ Table S_perm
caption('Table S_perm', 'Joint zooplankton permutation test, all eight '
        'targets × four validation schemes (B = 100 permutations each). The '
        'five zooplankton columns were jointly row-permuted before the full '
        'nested-CV pipeline was re-run, so the null preserves the '
        'environmental information and the tuning procedure. Observed gain = '
        'ΔR²_OOF (ΔAUC for exceedance); empirical p = (1 + #{pseudo-gain ≥ '
        'observed}) / (B + 1). Species richness serves as a negative '
        'control. The three headline targets are shown in Figure S_perm.')
sm = pd.read_csv(os.path.join(RES, 'phaseC_permutation_summary.csv'))
rows = []
for sch in SCHEME_ORDER:
    for t in TARGET_ORDER + ['eutrophic']:
        g = sm[(sm.scheme == sch) & (sm.target == t)]
        if not len(g):
            continue
        r = g.iloc[0]
        rows.append([SCHEME_LABEL[sch], TARGET_LABEL[t],
                     'ΔAUC' if t == 'eutrophic' else 'ΔR²_OOF',
                     f"{r['observed_gain']:+.3f}",
                     f"{r['null_mean']:.3f} ({r['null_sd']:.3f})",
                     f"[{r['null_q2.5']:.3f}, {r['null_q97.5']:.3f}]",
                     f"{r['z_score']:.2f}", pfmt(r['p_empirical'])])
table(['Validation scheme', 'Target', 'Metric', 'Observed gain',
       'Null mean (SD)', 'Null 95% interval', 'z', 'Empirical p'], rows)

# ========================================================== Table S_tuning
caption('Table S_tuning', 'Hyperparameter search ranges used for ALL nested '
        'cross-validation analyses. Within every outer training fold an '
        'exhaustive grid search over these ranges was run (inner 5-fold CV, '
        f'fixed seed {C.INNER_SEED}; shuffled KFold for regression, '
        'stratified KFold for classification; scoring R² / ROC-AUC); the '
        'selected model was refit on the outer training fold and evaluated '
        'once on the held-out outer fold, so tuning and evaluation never '
        'share data. The same grid was used for every target, feature set, '
        'scheme, repetition, and for the ablation, permutation and final '
        'SHAP models. The grid is centred on the configuration space of the '
        'original submission and extended towards the boundaries that the '
        'exploratory phase pressed. Note the parameterization difference: '
        'regression elastic net uses alpha (overall penalty strength), '
        'penalized logistic regression uses C = inverse regularization '
        'strength (scikit-learn convention); both grids are listed. '
        'Parameters with a single listed value were held fixed.')
tg = pd.read_csv(os.path.join(RES, 'tableS_tuning_grids.csv'))
rows = [[r['task'], r['algorithm'], r['hyperparameter'],
         r['searched_values'], r['grid_size']] for _, r in tg.iterrows()]
table(['Task', 'Algorithm', 'Hyperparameter', 'Searched values',
       'Grid combinations'], rows)

# ====================================================== Table S_estimators
caption('Table S_estimators', 'Exact estimator specifications (scikit-learn '
        '1.x / xgboost). The manuscript labels "SVR" and "ElasticNet" denote, '
        'for the classification task, the analogous estimators SVC and '
        'elastic-net-penalized logistic regression. Scaled inputs = '
        'standardization (zero mean, unit variance) fitted inside the CV '
        'pipeline on each training fold only. No post-hoc probability '
        'calibration was applied beyond what is stated.')
est_rows = [
    ['XGBoost', 'Regression', 'xgboost.XGBRegressor',
     'random_state = 34; n_jobs = 1; tuned/fixed values in Table S_tuning',
     'no', '—'],
    ['XGBoost', 'Classification', 'xgboost.XGBClassifier',
     'random_state = 34; eval_metric = logloss; scale_pos_weight = '
     'N_negative/N_positive of each outer training fold',
     'no', 'native logistic output of the boosted ensemble; no extra '
     'calibration'],
    ['Random forest', 'Regression', 'sklearn RandomForestRegressor',
     'random_state = 34', 'no', '—'],
    ['Random forest', 'Classification', 'sklearn RandomForestClassifier',
     'random_state = 34; class_weight = balanced', 'no',
     'mean of per-tree class fractions; no calibration'],
    ['SVR', 'Regression', 'sklearn.svm.SVR',
     'RBF kernel; ε-insensitive loss (ε tuned)', 'yes', '—'],
    ['SVR (= SVC)', 'Classification', 'sklearn.svm.SVC',
     'RBF kernel; class_weight = balanced; random_state = 34', 'yes',
     'probability = True: Platt scaling fitted by internal 5-fold CV on the '
     'training fold'],
    ['ElasticNet', 'Regression', 'sklearn.linear_model.ElasticNet',
     'max_iter = 10000; penalty strength alpha, mixing l1_ratio', 'yes', '—'],
    ['ElasticNet (= penalized logistic)', 'Classification',
     'sklearn LogisticRegression',
     'penalty = elasticnet; solver = saga; class_weight = balanced; '
     'max_iter = 5000; C = inverse regularization strength, mixing l1_ratio',
     'yes', 'native logistic probabilities; no extra calibration'],
]
table(['Manuscript label', 'Task', 'Implementation',
       'Settings (beyond library defaults)', 'Scaled inputs',
       'Probability output / calibration'], est_rows)

# =================================================== Table S_gainconc
caption('Table S_gainconc', 'Decomposition of the zooplankton gain across '
        'sample strata (XGBoost, site-grouped folds, per-sample squared-error '
        'reduction Env → Env+Zoo on the 20-repetition mean OOF predictions). '
        'Sample share vs. share of the total error reduction contributed by '
        'each stratum; mean improvement = mean per-sample reduction of '
        'squared error (transformed scale).')
gc = pd.read_csv(os.path.join(RES, 'tableS_gain_concentration.csv'))
rows = [[TARGET_LABEL.get(r['target'], r['target']), r['grouping'], r['level'],
         int(r['n']), f"{r['sample_share_pct']:.1f}",
         f"{r['reduction_share_pct']:.1f}", f"{r['mean_improvement']:.4f}",
         f"{r['pct_samples_improved']:.1f}"] for _, r in gc.iterrows()]
table(['Target', 'Grouping', 'Stratum', 'n', 'Sample share (%)',
       'Error-reduction share (%)', 'Mean improvement',
       'Samples improved (%)'], rows)

caption('Table S_ploima', 'Occurrence and biomass distribution of Ploima '
        '(biomass, mg L⁻¹) overall and per region.')
pl = pd.read_csv(os.path.join(RES, 'ploima_distribution_r34b.csv'))
rows = [[r['group'], int(r['n']), f"{r['present_pct']:.1f}",
         f"{r['median_nonzero']:.4f}", f"{r['q25']:.4f}", f"{r['q75']:.4f}",
         f"{r['max']:.4f}"] for _, r in pl.iterrows()]
table(['Group', 'n', 'Occurrence (%)', 'Median (non-zero)', 'Q25', 'Q75',
       'Max'], rows)

doc.save(OUT)
print('written:', OUT)
