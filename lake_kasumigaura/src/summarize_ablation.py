# -*- coding: utf-8 -*-
"""Summarize ablation + SHAP results for the Kasumigaura main model ZooConcClim.

Pairs ablation_oof.csv (ZooTop1 = Env + fold-selected order's conc+climM pair)
row-wise with the Env / ZooConcClim rows of gain_reg.csv (identical fold seeds)
and computes:
  results/ablation_summary.csv  per target: Env / ZooTop1 / Full means,
                                paired deltas vs Env (Nadeau-Bengio p, 2.5-97.5
                                percentile CI over 20 repeats), recovery % =
                                d(ZooTop1) / d(Full), modal selected order
  results/ablation_selfreq.csv  per target x order: fraction of the 100 outer
                                folds (20 reps x 5) in which the order was the
                                fold-internal top-1 candidate
  results/shap_shares.csv       per target x order: share of total mean|SHAP|
                                (conc + climM columns pooled), mean over reps,
                                plus Env total and zoo total shares
  results/shap_layers.csv       per target: zoo share of total attribution and
                                its split into concurrent vs monthly-archive
                                layers (share of the zoo attribution)
"""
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

ZOO = ["Zoo_Ploima", "Zoo_Cyclopoida", "Zoo_Calanoida", "Zoo_Diplostraca",
       "Zoo_nauplii"]
TARGETS = ["Chl", "Total_Phyto", "Cyanobacteriota", "Bacillariophyta",
           "Chlorophyta", "Cryptophyta"]


def nb_p(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan
    se = d.std(ddof=1) * np.sqrt(1 / len(d) + 0.25)
    return 2 * stats.t.sf(abs(d.mean()) / se, df=len(d) - 1) if se > 0 else np.nan


# ------------------------------------------------- ablation summary (paired)
gain = pd.read_csv(os.path.join(RES, "gain_reg.csv"))
abl = pd.read_csv(os.path.join(RES, "ablation_oof.csv"))
sel = pd.read_csv(os.path.join(RES, "ablation_sel.csv"))

wide = gain[gain.featset.isin(["Env", "ZooConcClim"])].pivot_table(
    index=["target", "rep"], columns="featset", values="oof_r2")
wide = wide.join(abl.set_index(["target", "rep"])["oof_r2"].rename("ZooTop1"))
assert not wide.isna().any().any(), "unpaired (target, rep) rows"

rows = []
for tg in TARGETS:
    g = wide.loc[tg]
    d_top = (g["ZooTop1"] - g["Env"]).values
    d_full = (g["ZooConcClim"] - g["Env"]).values
    freq = sel[sel.target == tg]["selected"].value_counts(normalize=True)
    lo, hi = np.percentile(d_top, [2.5, 97.5])
    rows.append({
        "target": tg, "n_rep": len(g),
        "r2_env": g["Env"].mean(), "r2_top1": g["ZooTop1"].mean(),
        "r2_full": g["ZooConcClim"].mean(),
        "d_top1_vs_env": d_top.mean(), "p_top1_vs_env": nb_p(d_top),
        "ci_top1_vs_env": f"[{lo:+.3f},{hi:+.3f}]",
        "d_full_vs_env": d_full.mean(),
        "recovery_pct": 100 * d_top.mean() / d_full.mean(),
        "d_top1_vs_full": (g["ZooTop1"] - g["ZooConcClim"]).mean(),
        "p_top1_vs_full": nb_p((g["ZooTop1"] - g["ZooConcClim"]).values),
        "modal_order": freq.index[0], "modal_freq": freq.iloc[0],
    })
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(RES, "ablation_summary.csv"), index=False,
            encoding="utf-8-sig")
print("=" * 110)
print(summ.round(3).to_string(index=False))

fr = (sel.groupby("target")["selected"].value_counts(normalize=True)
      .unstack(fill_value=0.0).reindex(TARGETS)
      .reindex(columns=ZOO, fill_value=0.0))
fr.to_csv(os.path.join(RES, "ablation_selfreq.csv"), encoding="utf-8-sig")
print("\nselection frequency over 100 folds:")
print(fr.round(2).to_string())

# ------------------------------------------------- SHAP shares and layers
sh = pd.read_csv(os.path.join(RES, "shap_meanabs.csv"))
m = (sh.groupby(["target", "feature"])["mean_abs_shap"].mean()
     .unstack().reindex(TARGETS))
tot = m.sum(axis=1)

share_rows, layer_rows = [], []
for tg in TARGETS:
    r = m.loc[tg]
    conc = {z: r[f"{z}_conc"] for z in ZOO}
    clim = {z: r[f"{z}_climM"] for z in ZOO}
    zoo_tot = sum(conc.values()) + sum(clim.values())
    rec = {"target": tg,
           "env_share": 100 * (tot[tg] - zoo_tot) / tot[tg],
           "zoo_share": 100 * zoo_tot / tot[tg]}
    for z in ZOO:
        rec[z] = 100 * (conc[z] + clim[z]) / tot[tg]
    share_rows.append(rec)
    layer_rows.append({
        "target": tg, "zoo_share": 100 * zoo_tot / tot[tg],
        "conc_share_of_zoo": 100 * sum(conc.values()) / zoo_tot,
        "climM_share_of_zoo": 100 * sum(clim.values()) / zoo_tot,
    })

shares = pd.DataFrame(share_rows)
shares.to_csv(os.path.join(RES, "shap_shares.csv"), index=False,
              encoding="utf-8-sig")
layers = pd.DataFrame(layer_rows)
layers.to_csv(os.path.join(RES, "shap_layers.csv"), index=False,
              encoding="utf-8-sig")
print("\nSHAP shares (% of total mean|SHAP|, mean over reps):")
print(shares.round(1).to_string(index=False))
print("\ninformation-layer split of zoo attribution (%):")
print(layers.round(1).to_string(index=False))
print("\nwritten: ablation_summary / ablation_selfreq / shap_shares / "
      "shap_layers -> results/")
