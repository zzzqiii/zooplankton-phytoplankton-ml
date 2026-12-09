# -*- coding: utf-8 -*-
"""Summarize kasumi_rerun results: for every (target, featset) the paired delta
against BOTH baselines (Env and EnvAR), percentile CI over repeats and
Nadeau-Bengio corrected paired t (test/train ratio 0.25 for 5-fold).

Outputs: results/summary_reg.csv, results/summary_clf.csv; prints per-target
leaderboards sorted by delta vs Env."""
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
pd.set_option("display.width", 240)


def nb_p(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan
    se = d.std(ddof=1) * np.sqrt(1 / len(d) + 0.25)
    return 2 * stats.t.sf(abs(d.mean()) / se, df=len(d) - 1) if se > 0 else np.nan


def summarize(csv, metric):
    df = pd.read_csv(os.path.join(RES, csv))
    wide = df.pivot_table(index=["target", "rep"], columns="featset",
                          values=metric)
    rows = []
    for tg, g in wide.groupby(level="target"):
        for fname in g.columns:
            v = g[fname].dropna()
            if v.empty:
                continue
            rec = {"target": tg, "featset": fname, "n_rep": len(v),
                   "mean": v.mean()}
            for base in ("Env", "EnvAR"):
                if base in g.columns and fname != base:
                    d = (g[fname] - g[base]).dropna().values
                    if len(d):
                        rec[f"d_vs_{base}"] = d.mean()
                        rec[f"p_vs_{base}"] = nb_p(d)
                        if len(d) > 1:
                            lo, hi = np.percentile(d, [2.5, 97.5])
                            rec[f"ci_vs_{base}"] = f"[{lo:+.3f},{hi:+.3f}]"
            rows.append(rec)
    return pd.DataFrame(rows)


for csv, metric, out in [("gain_reg.csv", "oof_r2", "summary_reg.csv"),
                         ("exceed_clf.csv", "oof_auc", "summary_clf.csv")]:
    path = os.path.join(RES, csv)
    if not os.path.exists(path):
        print(f"({csv} not present yet, skipped)")
        continue
    summ = summarize(csv, metric)
    summ.to_csv(os.path.join(RES, out), index=False, encoding="utf-8-sig")
    print(f"\n{'=' * 100}\n{csv} -> {out}")
    for tg, g in summ.groupby("target"):
        print(f"\n--- {tg} (n_rep={int(g['n_rep'].max())}, metric={metric}) ---")
        cols = [c for c in ["featset", "mean", "d_vs_Env", "p_vs_Env",
                            "ci_vs_Env", "d_vs_EnvAR", "p_vs_EnvAR"]
                if c in g.columns]
        print(g.sort_values("d_vs_Env", ascending=False)[cols]
               .round(3).to_string(index=False))
