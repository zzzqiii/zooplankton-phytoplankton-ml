# -*- coding: utf-8 -*-
"""Central configuration for the ES&T revision re-analysis (China dataset).

All randomness, feature sets, targets, transforms and hyperparameter grids are
defined HERE and nowhere else. Decision log: docs/决策记录.md (D1-D6).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MASTER_CSV = os.path.join(ROOT, 'data_frozen', 'master_dataset_243.csv')
RESULTS_DIR = os.path.join(ROOT, 'results')
FIGURES_DIR = os.path.join(ROOT, 'figures')

SEED = 34                      # legacy master seed (submission used 34 throughout)
N_SPLITS = 5
N_REPEATS_EXPLORE = 10         # Phase B
N_REPEATS_FINAL = 20           # Phase C
INNER_SEED = SEED              # inner tuning folds fixed
# GridSearchCV parallelism; -1 occasionally kills loky workers on Windows,
# override via env REVISION_NJOBS if needed.
N_JOBS = int(os.environ.get('REVISION_NJOBS', 12))
N_JOBS = 12
# ---------------------------------------------------------------- features
# D1: EC / Illumination excluded (user decision 2026-11-10).
ENV_FEATURES = ['TN', 'TP', 'DO', 'pH', 'Turbidity', 'WaterTemp',
                'TN/TP', 'Latitude', 'Longitude', 'Season_code']    # 10, as submission
ZOO5 = ['Zoo_Anomopoda', 'Zoo_Calanoida', 'Zoo_Ctenopoda',
        'Zoo_Cyclopoida', 'Zoo_Ploima']                             # D2 variant: no Total
ZOO6 = ZOO5 + ['Total_zoo_biomass']                                 # submission set

FEATURE_SETS = {
    'Env':   ENV_FEATURES,
    'Comb5': ENV_FEATURES + ZOO5,     # D2: without Total_zoo_biomass
    'Comb6': ENV_FEATURES + ZOO6,     # D2: submission configuration
}

# ---------------------------------------------------------------- targets
# (column in master, transform). Transforms use NATURAL log as in submission.
# D3: total density evaluated under both 'log' (submission) and 'log1p'.
REG_TARGETS = {
    'density':        ('Total_phyto_density', 'log'),    # submission variant
    'density_log1p':  ('Total_phyto_density', 'log1p'),  # D3 comparison variant
    'Chl':            ('Chl', 'log1p'),
    'S':              ('S', None),
    'Chlorophyta':    ('Phyto_Chlorophyta', 'log1p'),
    'Cryptista':      ('Phyto_Cryptista', 'log1p'),
    'Bacillariophyta': ('Phyto_Bacillariophyta', 'log1p'),
    'Cyanobacteriota': ('Phyto_Cyanobacteriota', 'log1p'),
}
MAIN_REG_TARGETS = [t for t in REG_TARGETS if t != 'density_log1p']
EUTROPHIC_CHL = 10.0           # ug/L, >= threshold; no observation equals 10 exactly

# ---------------------------------------------------------------- grids
# 'fast'  = exactly the submission grid (Table S3 selections all fall inside it)
# 'mid'   = Phase C grid: FAST extended toward the boundaries Phase B pressed on
#           (lr 0.03 chosen 75%, n_estimators 300 chosen 72% -> extend downward;
#            max_depth 3 chosen 66% -> extend to 4). Superset of 'fast'.
# 'ext'   = enlarged superset (optional, heavy)
XGB_REG_GRID = {
    'fast': {'n_estimators': [300, 500], 'learning_rate': [0.03, 0.05],
             'max_depth': [2, 3], 'min_child_weight': [3, 5],
             'subsample': [0.7], 'colsample_bytree': [0.7],
             'reg_alpha': [1], 'reg_lambda': [10]},
    'mid':  {'n_estimators': [200, 300, 500], 'learning_rate': [0.01, 0.03, 0.05],
             'max_depth': [2, 3, 4], 'min_child_weight': [3, 5],
             'subsample': [0.7], 'colsample_bytree': [0.7],
             'reg_alpha': [1], 'reg_lambda': [10]},
    'ext':  {'n_estimators': [300, 500, 700], 'learning_rate': [0.01, 0.03, 0.05],
             'max_depth': [2, 3, 4], 'min_child_weight': [3, 5, 7],
             'subsample': [0.7, 0.8], 'colsample_bytree': [0.7],
             'reg_alpha': [1, 5], 'reg_lambda': [10, 20]},
}
RF_REG_GRID = {
    'fast': {'n_estimators': [200, 300], 'max_depth': [3, 4, 5],
             'max_features': [0.5, 0.7, 1.0]},
    'mid':  {'n_estimators': [200, 300], 'max_depth': [3, 4, 5, 6],
             'max_features': [0.5, 0.7, 1.0]},
    'ext':  {'n_estimators': [100, 200, 300], 'max_depth': [3, 4, 5, 6],
             'max_features': [0.5, 0.7, 0.9, 1.0]},
}
SVR_GRID = {
    'fast': {'model__C': [1, 10, 100], 'model__gamma': ['scale', 0.1],
             'model__kernel': ['rbf'], 'model__epsilon': [0.1]},
    'mid':  {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 0.01, 0.1],
             'model__kernel': ['rbf'], 'model__epsilon': [0.05, 0.1, 0.2]},
    'ext':  {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1],
             'model__kernel': ['rbf'], 'model__epsilon': [0.01, 0.1, 0.2]},
}
ENET_GRID = {
    'fast': {'model__alpha': [0.01, 0.1, 1.0], 'model__l1_ratio': [0.2, 0.5, 0.8]},
    'mid':  {'model__alpha': [0.001, 0.01, 0.1, 1.0],
             'model__l1_ratio': [0.1, 0.2, 0.5, 0.8, 0.9]},
    'ext':  {'model__alpha': [0.001, 0.01, 0.1, 1.0],
             'model__l1_ratio': [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]},
}
XGB_CLF_GRID = {
    'fast': {'n_estimators': [300, 500], 'learning_rate': [0.03, 0.05],
             'max_depth': [2, 3], 'min_child_weight': [3, 5],
             'subsample': [0.8], 'colsample_bytree': [0.7],
             'reg_alpha': [1], 'reg_lambda': [10]},
    'mid':  {'n_estimators': [200, 300, 500], 'learning_rate': [0.01, 0.03, 0.05],
             'max_depth': [2, 3, 4], 'min_child_weight': [3, 5],
             'subsample': [0.8], 'colsample_bytree': [0.7],
             'reg_alpha': [1], 'reg_lambda': [10]},
    'ext':  {'n_estimators': [300, 500, 700], 'learning_rate': [0.01, 0.03, 0.05],
             'max_depth': [2, 3, 4], 'min_child_weight': [3, 5, 7],
             'subsample': [0.7, 0.8], 'colsample_bytree': [0.7],
             'reg_alpha': [1, 5], 'reg_lambda': [10, 20]},
}
RF_CLF_GRID = RF_REG_GRID
SVC_GRID = {
    'fast': {'model__C': [1, 10, 100], 'model__gamma': ['scale', 0.1],
             'model__kernel': ['rbf']},
    'mid':  {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 0.01, 0.1],
             'model__kernel': ['rbf']},
    'ext':  {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1],
             'model__kernel': ['rbf']},
}
LOGREG_GRID = {
    'fast': {'model__C': [0.1, 1, 10], 'model__l1_ratio': [0.2, 0.5, 0.8]},
    'mid':  {'model__C': [0.01, 0.1, 1, 10], 'model__l1_ratio': [0.1, 0.2, 0.5, 0.8, 0.9]},
    'ext':  {'model__C': [0.01, 0.1, 1, 10, 100], 'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]},
}

ALGOS = ['XGB', 'RF', 'SVR', 'ElasticNet']
