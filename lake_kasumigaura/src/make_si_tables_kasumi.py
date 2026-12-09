# -*- coding: utf-8 -*-
"""SI tables for the Kasumigaura case study (final 10-featureset presentation,
2026-11-26 decision; no target-AR groups anywhere).

Outputs (results/si_tables/):
  tableS7_kasumi_gain.csv     10 reported feature sets x 6 targets: mean OOF
                              R2, paired delta vs Env, NB-corrected p, 2.5-97.5
                              percentile CI (yearblock x 20 repeats).
  tableS_kasumi_blocked.csv   deterministic stricter schemes (chronological
                              TimeSeriesSplit, leave-one-station-out):
                              Env / Comb5 / ZooConcClim x 6 targets, pooled +
                              per-fold R2.
  tableS_kasumi_ablation.csv  fold-internal ablation: Env/top-1/full R2,
                              delta + p + CI, recovery %, modal order, and
                              per-order selection frequencies.
  tableS_kasumi_clf.csv       Chl-a exceedance classification (3 thresholds
                              x Env/Comb5/ZooConcClim): mean OOF AUC, delta
                              vs Env, p, CI.
  captions_kasumi_si.md       English captions for all four tables.
"""
import io
import os
import sys

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "si_tables")
os.makedirs(OUT, exist_ok=True)

TARGETS = ["Chl", "Total_Phyto", "Cyanobacteriota", "Bacillariophyta",
           "Chlorophyta", "Cryptophyta"]
TLAB = {"Chl": "Chl-a", "Total_Phyto": "Total phytoplankton",
        "Cyanobacteriota": "Cyanobacteriota", "Bacillariophyta":
        "Bacillariophyta", "Chlorophyta": "Chlorophyta",
        "Cryptophyta": "Cryptophyta"}
FEATSETS = ["Env", "Comb5", "ZooConcClim", "ZooLag1", "ZooEvery2",
            "ZooEvery3", "ZooEvery6", "ZooClimM", "ZooClimS", "ZooSite"]
FLAB = {"Env": "Env (baseline)", "Comb5": "Env + zoo concurrent",
        "ZooConcClim": "Env + zoo concurrent + monthly archive (main)",
        "ZooLag1": "Env + zoo most recent visit",
        "ZooEvery2": "Env + zoo retained every 2 months",
        "ZooEvery3": "Env + zoo retained every 3 months",
        "ZooEvery6": "Env + zoo retained every 6 months",
        "ZooClimM": "Env + zoo same-month historical mean",
        "ZooClimS": "Env + zoo same-season historical mean",
        "ZooSite": "Env + zoo per-station historical mean"}
ZOO = ["Zoo_Ploima", "Zoo_Cyclopoida", "Zoo_Calanoida", "Zoo_Diplostraca",
       "Zoo_nauplii"]

summ = pd.read_csv(os.path.join(RES, "summary_reg.csv"))
blocked = pd.read_csv(os.path.join(RES, "blocked_reg.csv"))
abl = pd.read_csv(os.path.join(RES, "ablation_summary.csv"))
selfreq = pd.read_csv(os.path.join(RES, "ablation_selfreq.csv")).set_index("target")
sclf = pd.read_csv(os.path.join(RES, "summary_clf.csv"))

# ------------------------------------------------- Table S7: gains
rows = []
for tg in TARGETS:
    for fs in FEATSETS:
        r = summ[(summ.target == tg) & (summ.featset == fs)].iloc[0]
        rows.append({
            "Target": TLAB[tg], "Feature set": FLAB[fs],
            "Mean OOF R2": round(r["mean"], 3),
            "Delta vs Env": "" if fs == "Env" else round(r["d_vs_Env"], 3),
            "95% interval": "" if fs == "Env" else r["ci_vs_Env"],
            "Corrected p": "" if fs == "Env" else float(f"{r['p_vs_Env']:.2g}"),
        })
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tableS7_kasumi_gain.csv"),
                          index=False, encoding="utf-8-sig")

# ------------------------------------------------- Table: blocked schemes
SLAB = {"temporal": "Chronological (TimeSeriesSplit)",
        "station": "Leave-one-station-out"}
rows = []
for scheme in ["temporal", "station"]:
    for tg in TARGETS:
        for fs in ["Env", "Comb5", "ZooConcClim"]:
            g = blocked[(blocked.scheme == scheme) & (blocked.target == tg)
                        & (blocked.featset == fs)]
            pooled = g[g.fold == "pooled"].iloc[0]
            per = g[g.fold != "pooled"]
            rows.append({
                "Scheme": SLAB[scheme], "Target": TLAB[tg],
                "Feature set": FLAB[fs],
                "Pooled R2": round(pooled["r2"], 3),
                "Per-fold R2": "; ".join(
                    f"{f.fold.replace('test_station_', 'st.')}: {f.r2:.3f}"
                    for f in per.itertuples()),
                "n tested": int(pooled["n_test"]),
            })
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tableS_kasumi_blocked.csv"),
                          index=False, encoding="utf-8-sig")

# ------------------------------------------------- Table: ablation
rows = []
for tg in TARGETS:
    r = abl[abl.target == tg].iloc[0]
    rec = {
        "Target": TLAB[tg],
        "R2 Env": round(r["r2_env"], 3),
        "R2 Env + top-1 order": round(r["r2_top1"], 3),
        "R2 full (5 orders)": round(r["r2_full"], 3),
        "Delta top-1 vs Env": round(r["d_top1_vs_env"], 3),
        "95% interval": r["ci_top1_vs_env"],
        "Corrected p": float(f"{r['p_top1_vs_env']:.2g}"),
        "Recovery of full gain (%)": round(r["recovery_pct"], 0),
        "Modal selected order": r["modal_order"].replace("Zoo_", ""),
    }
    for z in ZOO:
        rec[f"Sel. freq. {z.replace('Zoo_', '')} (%)"] = round(
            100 * selfreq.loc[tg, z], 0)
    rows.append(rec)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tableS_kasumi_ablation.csv"),
                          index=False, encoding="utf-8-sig")

# ------------------------------------------------- Table: classification
CLAB = {"Chl_exceed64.2": "64.2 ug/L (TSIm > 70, primary)",
        "Chl_exceedQ50": "56.0 ug/L (median)",
        "Chl_exceedQ75": "77.0 ug/L (75th percentile)"}
rows = []
for tgt, lab in CLAB.items():
    for fs in ["Env", "Comb5", "ZooConcClim"]:
        r = sclf[(sclf.target == tgt) & (sclf.featset == fs)].iloc[0]
        rows.append({
            "Threshold": lab, "Feature set": FLAB[fs],
            "Mean OOF AUC": round(r["mean"], 3),
            "Delta vs Env": "" if fs == "Env" else round(r["d_vs_Env"], 4),
            "95% interval": "" if fs == "Env" else r["ci_vs_Env"],
            "Corrected p": "" if fs == "Env" else float(f"{r['p_vs_Env']:.2g}"),
        })
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tableS_kasumi_clf.csv"),
                          index=False, encoding="utf-8-sig")

# ------------------------------------------------- captions
CAPTIONS = """# Kasumigaura SI table captions (English drafts, 2026-11-27)

**Table S7. Zooplankton gains at Lake Kasumigaura under the primary year-blocked scheme.**
Out-of-fold R2 (year-blocked 5-fold cross-validation, 20 repeats, n = 806
complete cases; nested-tuned XGBoost identical to the main-dataset protocol)
for the environmental baseline and the nine zooplankton-augmented feature
sets reported in the text: the concurrent five orders, the main model adding
each order's same-calendar-month historical mean, and the reduced-sampling
menu (most recent visit; visits retained every 2, 3, or 6 months; expanding
same-month, same-season and per-station historical means). Deltas are paired
on identical folds; p values use the Nadeau-Bengio correction; intervals are
2.5-97.5 percentiles over repeats. All historical features use only
observations preceding the prediction date.

**Table S[blocked]. Deterministic stricter validation schemes.**
Pooled and per-fold out-of-fold R2 under chronological validation
(TimeSeriesSplit with five folds on the ordered unique sampling dates,
training strictly preceding testing; the earliest block is never tested,
n tested = 667) and leave-one-station-out validation (two folds; pooled R2
mixes between-station level differences, so per-station values are shown),
for the environmental baseline, the concurrent-zooplankton model and the main
concurrent-plus-archive model. Same nested tuning as Table S7.

**Table S[ablation]. Fold-internal single-order ablation of the main model.**
For each target, out-of-fold R2 of the environmental baseline, of the model
adding only the top-1 order (the order whose paired concurrent and archive
columns achieved the best inner-CV score within each training fold), and of
the full five-order main model; the paired gain of the top-1 model over Env
(Nadeau-Bengio p, percentile interval), the share of the full-model gain it
recovers, and the frequency with which each order was selected across the
100 training folds (year-blocked, 20 repeats, folds identical to Table S7).

**Table S[clf]. Chl-a exceedance classification.**
Out-of-fold AUC (year-blocked, 20 repeats) for exceedance of the primary
threshold 64.2 ug/L, the Chl-a level at which the modified trophic state
index TSIm = 10 x (2.46 + ln(Chl)/ln 2.5) crosses 70 (hypereutrophic;
positive rate 38.7%), and two distribution-based sensitivity thresholds.
Feature sets and inference as in Table S7. Lower TSIm boundaries (1.6, 10.2,
26.3 ug/L) are exceeded in over 90% of samples and cannot support
classification in this hypereutrophic lake; the Chinese-dataset threshold of
10 ug/L is likewise unusable (99.1% positive).
"""
with open(os.path.join(OUT, "captions_kasumi_si.md"), "w",
          encoding="utf-8") as f:
    f.write(CAPTIONS)

print("written 4 tables + captions ->", OUT)
