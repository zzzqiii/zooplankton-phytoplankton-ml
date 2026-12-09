# -*- coding: utf-8 -*-
"""Split the mixed-schema phaseC_ablation.csv (reg rows 10 fields incl. 4
metrics; clf rows 11 fields incl. 5 metrics; selected_top1 JSON may contain
commas) into phaseC_ablation_reg.csv and phaseC_ablation_clf.csv."""
import csv, os
import config as C

IN = os.path.join(C.RESULTS_DIR, 'phaseC_ablation.csv')
REG_COLS = ['target', 'task', 'scheme', 'config', 'repeat',
            'oof_r2', 'rmse_t', 'mae_orig', 'smape_orig', 'selected_top1']
CLF_COLS = ['target', 'task', 'scheme', 'config', 'repeat',
            'auc', 'pr_auc', 'balacc', 'f1', 'mcc', 'selected_top1']

reg, clf = [], []
with open(IN, encoding='utf-8-sig', newline='') as f:
    rd = csv.DictReader(f)
    for row in rd:
        row.pop(None, None)          # drop overflow from malformed short rows
        if row.get('task') == 'reg':
            reg.append({k: row.get(k, '') for k in REG_COLS})
        else:
            clf.append({k: row.get(k, '') for k in CLF_COLS})

# the malformed file: some clf rows were written under a reg header, so values
# land shifted. Reconstruct defensively from the raw text instead.
def raw_split():
    with open(IN, encoding='utf-8-sig', newline='') as f:
        lines = f.read().splitlines()
    hdr = next(csv.reader([lines[0]]))
    out = {'reg': [], 'clf': []}
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = next(csv.reader([ln]))
        task = parts[1]
        if task == 'reg':
            out['reg'].append(dict(zip(REG_COLS, parts)))
        else:
            out['clf'].append(dict(zip(CLF_COLS, parts)))
    return out

data = raw_split()
for name, cols, key in [('phaseC_ablation_reg.csv', REG_COLS, 'reg'),
                        ('phaseC_ablation_clf.csv', CLF_COLS, 'clf')]:
    path = os.path.join(C.RESULTS_DIR, name)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data[key])
    print(f'{name}: {len(data[key])} rows')
