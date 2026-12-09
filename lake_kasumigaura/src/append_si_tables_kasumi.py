# -*- coding: utf-8 -*-
"""Append the four Lake Kasumigaura SI tables to
revision2026/manuscript/SI_tables_Result2.docx (appends after the existing
China-dataset tables; manual edits to those parts survive).

Source CSVs: kasumi_rerun/results/si_tables/ (made by make_si_tables_kasumi.py)
Captions: English drafts from captions_kasumi_si.md (2026-11-27).

Safety: before appending, a one-time backup of the current docx is written to
SI_tables_backup_pre_kasumi.docx. To re-run this script, first restore the
docx from that backup (otherwise the kasumi section is appended twice).

Tables appended (working labels; final numbering at SI assembly):
  * Table S7               zooplankton gains, 10 feature sets x 6 targets
  * Table S_kasumi_blocked chronological + leave-one-station-out validation
  * Table S_kasumi_ablation fold-internal single-order ablation
  * Table S_kasumi_clf     Chl-a exceedance classification
"""
import os
import shutil
import pandas as pd
from docx import Document
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # kasumi_rerun/
SI = os.path.join(ROOT, 'results', 'si_tables')
MAN = os.path.join(os.path.dirname(ROOT), 'manuscript')
DOCX = os.path.join(MAN, 'SI_tables_Result2.docx')
BACKUP = os.path.join(MAN, 'SI_tables_backup_pre_kasumi.docx')

if not os.path.exists(BACKUP):
    shutil.copy2(DOCX, BACKUP)
    print('backup written ->', BACKUP)
else:
    print('backup already exists (NOT overwritten):', BACKUP)
    print('  -> if re-running, restore the docx from this backup first.')

doc = Document(DOCX)


def caption(label, text):
    p = doc.add_paragraph()
    r = p.add_run(label + '.')
    r.bold = True
    p.add_run(' ' + text)


def pretty(v):
    s = str(v)
    if s in ('nan', 'None'):
        return ''
    s = s.replace('ug/L', 'µg/L')
    return s


def table(header, rows, font=7):
    tb = doc.add_table(rows=1, cols=len(header))
    tb.style = 'Table Grid'
    for j, h in enumerate(header):
        tb.rows[0].cells[j].text = str(h)
    for row in rows:
        cells = tb.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = pretty(v)
    for i, r_ in enumerate(tb.rows):
        for c_ in r_.cells:
            for par in c_.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(font)
                    if i == 0:
                        run.bold = True
    doc.add_paragraph()


def add_csv(path, header_map=None):
    df = pd.read_csv(path)
    cols = list(df.columns)
    header = [(header_map or {}).get(c, c).replace('R2', 'R²') for c in cols]
    rows = [['' if pd.isna(v) else v for v in r] for r in df.itertuples(index=False)]
    table(header, rows)


doc.add_page_break()
doc.add_heading('Supporting Information tables — Lake Kasumigaura '
                '(Results 3.6)', level=1)
doc.add_paragraph('Working table labels; final numbering assigned at SI '
                  'assembly. Unless stated otherwise, values are '
                  'out-of-fold estimates under year-blocked 5-fold '
                  'cross-validation (20 repeats, n = 806 complete cases) '
                  'with nested hyperparameter tuning identical to the '
                  'main-dataset protocol; deltas are paired on identical '
                  'folds, p values use the Nadeau-Bengio correction, and '
                  'intervals are 2.5th-97.5th percentiles over repeats.')

# ================================================================= Table S7
caption('Table S7', 'Zooplankton gains at Lake Kasumigaura under the primary '
        'year-blocked scheme. Out-of-fold R² for the environmental baseline '
        'and the nine zooplankton-augmented feature sets reported in the '
        'text: the concurrent five orders, the main model adding each '
        'order’s same-calendar-month historical mean, and the '
        'reduced-sampling menu (most recent visit; visits retained every 2, '
        '3, or 6 months; expanding same-month, same-season and per-station '
        'historical means). All historical features use only observations '
        'preceding the prediction date. Shown in Figure 6a,b.')
add_csv(os.path.join(SI, 'tableS7_kasumi_gain.csv'),
        {'Mean OOF R2': 'Mean R²_OOF', 'Delta vs Env': 'Δ vs Env',
         'Corrected p': 'p (NB)'})

# ===================================================== Table S_kasumi_blocked
caption('Table S_kasumi_blocked', 'Deterministic stricter validation '
        'schemes. Pooled and per-fold out-of-fold R² under chronological '
        'validation (TimeSeriesSplit with five folds on the ordered unique '
        'sampling dates, training strictly preceding testing; the earliest '
        'block is never tested, n tested = 667) and leave-one-station-out '
        'validation (two folds; pooled R² mixes between-station level '
        'differences, so per-station values are shown), for the '
        'environmental baseline, the concurrent-zooplankton model and the '
        'main concurrent-plus-archive model. Same nested tuning as Table '
        'S7; both schemes are deterministic (no repeats).')
add_csv(os.path.join(SI, 'tableS_kasumi_blocked.csv'),
        {'Pooled R2': 'Pooled R²', 'Per-fold R2': 'Per-fold R²'})

# ==================================================== Table S_kasumi_ablation
caption('Table S_kasumi_ablation', 'Fold-internal single-order ablation of '
        'the main model. For each target, out-of-fold R² of the '
        'environmental baseline, of the model adding only the top-1 order '
        '(the order whose paired concurrent and archive columns achieved '
        'the best inner-CV score within each training fold), and of the '
        'full five-order main model; the paired gain of the top-1 model '
        'over Env (NB-corrected p, percentile interval), the share of the '
        'full-model gain it recovers, and the frequency with which each '
        'order was selected across the 100 training folds (year-blocked, '
        '20 repeats, folds identical to Table S7). Shown in Figure 6c,d.')
add_csv(os.path.join(SI, 'tableS_kasumi_ablation.csv'),
        {'R2 Env': 'R² Env', 'R2 Env + top-1 order': 'R² Env + top-1 order',
         'R2 full (5 orders)': 'R² full (5 orders)',
         'Delta top-1 vs Env': 'Δ top-1 vs Env', 'Corrected p': 'p (NB)'})

# ========================================================= Table S_kasumi_clf
caption('Table S_kasumi_clf', 'Chl-a exceedance classification. Out-of-fold '
        'AUC (year-blocked, 20 repeats) for exceedance of the primary '
        'threshold 64.2 µg/L, the Chl-a level at which the modified trophic '
        'state index TSIm = 10 × (2.46 + ln(Chl)/ln 2.5) crosses 70 '
        '(hypereutrophic; positive rate 38.7%), and two distribution-based '
        'sensitivity thresholds. Feature sets and inference as in Table S7. '
        'Lower TSIm boundaries (1.6, 10.2, 26.3 µg/L) are exceeded in over '
        '90% of samples and cannot support classification in this '
        'hypereutrophic lake; the Chinese-dataset threshold of 10 µg/L is '
        'likewise unusable (99.1% positive).')
add_csv(os.path.join(SI, 'tableS_kasumi_clf.csv'),
        {'Delta vs Env': 'Δ vs Env', 'Corrected p': 'p (NB)'})

doc.save(DOCX)
print('appended 4 Kasumigaura tables ->', DOCX)
