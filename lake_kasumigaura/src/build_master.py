# -*- coding: utf-8 -*-
"""Build the kasumi_rerun master table (v3) = frozen v2 master + Cryptophyta.

Strategy: do NOT re-derive the whole table. Load the audited v2 master
(data_frozen/kasumi/kasumi_master_v2.csv), re-parse ONLY the phytoplankton
sheets with a 4-phylum mapping (adding Cryptophyta), assert that the three
existing phyla and Total_Phyto reproduce the v2 columns bit-for-bit on every
shared (Date, Station) row, then merge Cryptophyta in.

Output: kasumi_rerun/data/kasumi_master_v3.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                    # kasumi_rerun/
REV = os.path.dirname(PKG)                     # revision2026/
RAW = os.path.join(os.path.dirname(REV), "data", "kasumi")
V2 = os.path.join(REV, "data_frozen", "kasumi", "kasumi_master_v2.csv")
OUT = os.path.join(PKG, "data", "kasumi_master_v3.csv")

PHY_X = os.path.join(RAW, "10_phytoplankton_eng_v20251014.xlsx")
ID_COL = "Taxonomic ID_low res. from 2020"

tax = pd.read_excel(PHY_X, sheet_name="Taxon list", header=1)
tax.columns = [str(c).strip() for c in tax.columns]
tax = tax[tax[ID_COL].astype(str).str.startswith("K")]
oldphy = "phylum until Nov. 2020 at sta.3"
oldcls = [c for c in tax.columns if c.startswith("class  until")
          or c.startswith("class until")][0]

# 4-phylum mapping: v2 rules verbatim, plus Cryptophyta
id2phy = {}
for _, r in tax.iterrows():
    tid = str(r[ID_COL]).strip()
    p, c = str(r[oldphy]).strip(), str(r[oldcls]).strip()
    if p == "Cyanobacteria":
        phy = "Cyanobacteriota"
    elif c == "Bacillariophyceae":
        phy = "Bacillariophyta"
    elif p == "Chlorophyta":
        phy = "Chlorophyta"
    elif p == "Cryptophyta":
        phy = "Cryptophyta"
    else:
        phy = None
    if tid in id2phy:
        assert id2phy[tid] == phy or phy is None or id2phy[tid] is None, \
            f"phyto ID {tid} maps to two phyla ({id2phy[tid]} vs {phy})"
        id2phy[tid] = id2phy[tid] or phy
    else:
        id2phy[tid] = phy

frames = []
for sheet in ["78~low res. Sta.3", "78~low res. Sta.9"]:
    raw = pd.read_excel(PHY_X, sheet_name=sheet, header=None)
    ids = [str(v).strip() for v in raw.iloc[1]]
    data = raw.iloc[7:].reset_index(drop=True)
    dates = pd.to_datetime(data[0], errors="coerce")
    keep = dates.notna()
    data, dates = data[keep].reset_index(drop=True), dates[keep].reset_index(drop=True)
    sta = data[1].astype(int)
    vals = data.loc[:, 2:].apply(pd.to_numeric, errors="coerce")
    vals.columns = ids[2:]
    unknown = [c for c in vals.columns if c not in id2phy]
    assert not unknown, f"phyto IDs missing from taxon list: {unknown[:5]}"
    sampled = vals.notna().any(axis=1)
    rec = {"Date": dates.dt.normalize(), "Station": sta}
    for phy in ["Cyanobacteriota", "Bacillariophyta", "Chlorophyta", "Cryptophyta"]:
        cols = [c for c in vals.columns if id2phy[c] == phy]
        s = vals[cols].fillna(0).sum(axis=1)
        s[~sampled] = np.nan
        rec[phy] = s
    tot = vals.fillna(0).sum(axis=1)
    tot[~sampled] = np.nan
    rec["Total_Phyto"] = tot
    frames.append(pd.DataFrame(rec))
phy = pd.concat(frames, ignore_index=True)
dup = phy.duplicated(["Date", "Station"], keep=False)
if dup.any():
    print(f"PHYTO: {dup.sum()} duplicated (Date,Station) rows -> keeping first")
    phy = phy.drop_duplicates(["Date", "Station"], keep="first")

v2 = pd.read_csv(V2)
v2["Date"] = pd.to_datetime(v2["Date"])
m = v2.merge(phy, on=["Date", "Station"], how="left", suffixes=("", "_chk"))
assert len(m) == len(v2), "merge changed row count"

# regression test: existing phyla + total must reproduce v2 bit-for-bit
for col in ["Cyanobacteriota", "Bacillariophyta", "Chlorophyta", "Total_Phyto"]:
    a, b = m[col].values, m[f"{col}_chk"].values
    both = np.isfinite(a) & np.isfinite(b)
    assert (np.isfinite(a) == np.isfinite(b)).all(), f"{col}: NaN pattern differs"
    d = np.abs(a[both] - b[both])
    assert d.max() <= 1e-9 * max(1.0, np.abs(a[both]).max()), \
        f"{col}: max diff {d.max()}"
    print(f"  audit {col}: {both.sum()} rows identical (max diff {d.max():.2e})")

out = v2.copy()
out["Cryptophyta"] = m["Cryptophyta"].values   # not in v2 -> no _chk suffix
cc = out["Cryptophyta"].notna()
print(f"Cryptophyta: {cc.sum()} non-NaN rows, occurrence {(out['Cryptophyta'] > 0).sum()}"
      f" ({100 * (out['Cryptophyta'] > 0).sum() / cc.sum():.1f}% of sampled),"
      f" median(>0) {out.loc[out['Cryptophyta'] > 0, 'Cryptophyta'].median():.0f}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
out.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"written {OUT}  ({out.shape[0]} rows x {out.shape[1]} cols)")
