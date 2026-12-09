# -*- coding: utf-8 -*-
"""Split the mixed-schema phaseB_repeat_level.csv (reg rows: 13 cols, clf rows:
14 cols) into two clean files: phaseB_reg.csv and phaseB_clf.csv."""
import csv, os
import config as C

IN = os.path.join(C.RESULTS_DIR, 'phaseB_repeat_level.csv')
REG_COLS = ['task', 'target', 'transform', 'scheme', 'feature_set', 'repeat', 'algo', 'grid',
            'oof_r2', 'rmse_t', 'mae_orig', 'smape_orig', 'best_params']
CLF_COLS = ['task', 'target', 'transform', 'scheme', 'feature_set', 'repeat', 'algo', 'grid',
            'auc', 'pr_auc', 'balacc', 'f1', 'mcc', 'best_params']

reg_rows, clf_rows = [], []
with open(IN, encoding='utf-8-sig', newline='') as f:
    rd = csv.reader(f)
    header = next(rd)
    for row in rd:
        if row[0] == 'reg':
            reg_rows.append(row)
        elif row[0] == 'clf':
            clf_rows.append(row)
        else:
            raise ValueError(f'unexpected row start: {row[:3]}')

for name, cols, rows in [('phaseB_reg.csv', REG_COLS, reg_rows),
                         ('phaseB_clf.csv', CLF_COLS, clf_rows)]:
    out = os.path.join(C.RESULTS_DIR, name)
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    print(f'{name}: {len(rows)} rows')
