# -*- coding: utf-8 -*-
"""
p72a: LGALS3 axis re-analysis with direction-corrected ferroptosis scores.
Original manuscript claims (v3.3):
  - bulk GSE134697 (TLE hippocampus samples): LGALS3 ~ ferroptosis rho = 0.539, P = 0.028;
    LGALS3 ~ LDAM rho = 0.211, P = 0.42
  - sc GSE190452 microglial pseudobulk (n = 8): LGALS3 ~ ferroptosis | LDAM partial r = 0.82,
    P = 0.024; LGALS3 ~ LDAM | ferroptosis partial r = -0.05, P = 0.92
Re-computation: LGALS3 vs LDAM / FER_full / FER_pro / FER_anti / FER_net, marginal and
partial (controlling LDAM score), bulk (hippocampus-only n = 17 and full n = 34) and
sc pseudobulk (n = 8) + cell level.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata, t as tdist
from scipy import sparse

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT  = os.path.join(BASE, "results", "72_reanalysis_legacy")
CACHE70 = os.path.join(BASE, "results", "70_reanalysis_ferroptosis", "cache")
os.makedirs(OUT, exist_ok=True)

def residualize(v, Z):
    Zd = np.column_stack([np.ones(len(v)), Z])
    beta, *_ = np.linalg.lstsq(Zd, v, rcond=None)
    return v - Zd @ beta

def partial_spearman(x, y, covars):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([rankdata(c) for c in covars])
    ex, ey = residualize(rx, Z), residualize(ry, Z)
    r, _ = pearsonr(ex, ey)
    df = len(x) - 2 - len(covars)
    t = r * np.sqrt(df / max(1e-12, 1 - r ** 2))
    return r, 2 * tdist.sf(abs(t), df), len(x)

rows = []
def add(layer, cohort, subset, n_scope, x, y, scope, r, p, n):
    rows.append(dict(layer=layer, cohort=cohort, sample_subset=subset,
                     x=x, y=y, scope=scope, r=r, p=p, n=n))

# ---------------- bulk GSE134697 ----------------
e134 = pd.read_pickle(os.path.join(CACHE70, "GSE134697_vst.pkl"))
meta134 = pd.read_pickle(os.path.join(CACHE70, "GSE134697_meta.pkl")).set_index("sample")
s134 = pd.read_pickle(os.path.join(CACHE70, "scores134_gsvalike.pkl"))
lg = e134.loc["LGALS3"]
scores = ["LDAM_full", "FER_full", "FER_pro", "FER_anti", "FER_net"]

for subset_name, mask in [
    ("hippocampus_only", (meta134.loc[e134.columns, "tissue"] == "Hippocampus").values),
    ("all_samples", np.ones(e134.shape[1], bool)),
]:
    lgv = lg.values[mask]
    for y in scores:
        yv = s134[y].values[mask]
        r, p = spearmanr(lgv, yv)
        add("bulk", "GSE134697", subset_name, "marginal", "LGALS3", y,
            "marginal", float(r), float(p), int(mask.sum()))
        # partial controlling LDAM (skip when y is LDAM itself)
        if y != "LDAM_full":
            rp, pp, n = partial_spearman(lgv, yv, [s134["LDAM_full"].values[mask]])
            add("bulk", "GSE134697", subset_name, "partial_given_LDAM", "LGALS3", y,
                "partial|LDAM", rp, pp, n)
    # partial LGALS3 ~ LDAM | ferroptosis scores
    for fer in ["FER_full", "FER_pro", "FER_anti", "FER_net"]:
        rp, pp, n = partial_spearman(lgv, s134["LDAM_full"].values[mask],
                                     [s134[fer].values[mask]])
        add("bulk", "GSE134697", subset_name, "partial_given_" + fer, "LGALS3",
            "LDAM_full", f"partial|{fer}", rp, pp, n)

# ---------------- sc GSE190452 microglia ----------------
import anndata as ad
admg = ad.read_h5ad(os.path.join(BASE, "results", "58_trajectory", "microglia_dpt.h5ad"))
scs = pd.read_pickle(os.path.join(CACHE70, "scores_sc.pkl"))
obs = admg.obs

# LGALS3 normalized expression per cell
var_upper = admg.var_names.str.upper()
if "LGALS3" in set(var_upper):
    j = list(var_upper).index("LGALS3")
    X = admg.X
    lg_cell = np.asarray(X[:, j]).ravel() if not sparse.issparse(X) else X[:, j].toarray().ravel()
else:
    raise RuntimeError("LGALS3 not in microglia h5ad")
print("LGALS3 detection in microglia: {:.1%} nonzero".format((lg_cell > 0).mean()))

# cell-level correlations
for y in scores:
    r, p = spearmanr(lg_cell, scs[y].values)
    add("single_cell", "GSE190452_microglia", "all_cells", "marginal", "LGALS3", y,
        "marginal", float(r), float(p), len(lg_cell))
    if y != "LDAM_full":
        rp, pp, n = partial_spearman(lg_cell, scs[y].values, [scs["LDAM_full"].values])
        add("single_cell", "GSE190452_microglia", "all_cells", "partial_given_LDAM",
            "LGALS3", y, "partial|LDAM", rp, pp, n)

# donor pseudobulk: sum raw counts per donor -> CPM -> log1p
counts = admg.layers["counts"]
if not sparse.issparse(counts):
    counts = sparse.csr_matrix(counts)
donors = obs["sample"].values
ud = sorted(set(donors))
pb = np.zeros((len(ud), counts.shape[1]))
for i, d in enumerate(ud):
    pb[i] = np.asarray(counts[donors == d].sum(axis=0)).ravel()
pb_cpm = pb / pb.sum(axis=1, keepdims=True) * 1e4   # pseudo-CP10K
pb_log = np.log1p(pb_cpm)
pb_df = pd.DataFrame(pb_log, columns=var_upper.values, index=ud)
pb_df = pb_df.loc[:, ~pb_df.columns.duplicated()]
lg_pb = pb_df["LGALS3"].values
print("pseudobulk LGALS3 logCP10K:", np.round(lg_pb, 3))

donor_scores = pd.read_pickle(os.path.join(CACHE70, "sc_donor.pkl"))
donor_scores = donor_scores.loc[ud]
for y in scores:
    yv = donor_scores[y].values
    r, p = spearmanr(lg_pb, yv)
    add("donor_pseudobulk", "GSE190452_microglia", "n8_donors", "marginal",
        "LGALS3", y, "marginal", float(r), float(p), len(ud))
    if y != "LDAM_full":
        rp, pp, n = partial_spearman(lg_pb, yv, [donor_scores["LDAM_full"].values])
        add("donor_pseudobulk", "GSE190452_microglia", "n8_donors",
            "partial_given_LDAM", "LGALS3", y, "partial|LDAM", rp, pp, n)
for fer in ["FER_full", "FER_pro", "FER_anti", "FER_net"]:
    rp, pp, n = partial_spearman(lg_pb, donor_scores["LDAM_full"].values,
                                 [donor_scores[fer].values])
    add("donor_pseudobulk", "GSE190452_microglia", "n8_donors",
        "partial_given_" + fer, "LGALS3", "LDAM_full", f"partial|{fer}", rp, pp, n)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "lgals3_directional_correlations.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
print("p72a done.")
