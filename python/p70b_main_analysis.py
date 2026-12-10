# -*- coding: utf-8 -*-
"""
p70b: main re-analysis for reviewer M2 (LDAM-ferroptosis cornerstone r = 0.87).

A. Gene-set overlap report (set level + actually-scored level per dataset).
B. Direction-aware ferroptosis scoring (FerrDb driver = pro, suppressor = anti;
   dual-annotated genes excluded in primary analysis, included-in-both as sensitivity).
   Bulk: GSE134697 (n = 34, 17 paired hippocampus/neocortex) and GSE63808 (n = 129 TLE
   hippocampi). Single-cell: GSE190452 microglia (5,982 cells, scanpy score_genes,
   same engine as the original Python pipeline sc1b_annotate.py).
C. Partial Spearman correlations: bulk GSE63808 controlled for NNLS microglial
   proportion; GSE134697 controlled for tissue identity and for microglial
   infiltration score; single-cell controlled for log(total_counts) and
   log(n_genes_by_counts).

Scoring engines for bulk (original R pipeline used GSVA::gsva via gsvaParam):
  - "ssgsea": Barbie-2009 ssGSEA, alpha = 0.25, range-normalized ES.
  - "gsva_like": per-gene rank-ECDF -> inverse-normal transform, weighted random
    walk (tau = 1), signed max deviation. Approximates GSVA kernel method.
Both are validated against the saved original GSE63808 scores
(results/03_GSE63808_ssGSEA_scores.csv, computed with the R GSVA package).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata, t as tdist, norm

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT  = os.path.join(BASE, "results", "70_reanalysis_ferroptosis")
CACHE = os.path.join(OUT, "cache")

gs = pd.read_pickle(os.path.join(CACHE, "genesets.pkl"))

# ================= scoring engines =================
def _walk_score(sorted_vals, hit_mask, tau, normalize):
    """random-walk enrichment score on a sample sorted by decreasing statistic."""
    n = len(sorted_vals)
    nh = int(hit_mask.sum())
    if nh == 0 or nh == n:
        return np.nan
    w = np.abs(sorted_vals) ** tau
    hit_inc = np.where(hit_mask, w / w[hit_mask].sum(), 0.0)
    miss_dec = np.where(hit_mask, 0.0, 1.0 / (n - nh))
    walk = np.cumsum(hit_inc - miss_dec)
    mx, mn = walk.max(), walk.min()
    es = mx if abs(mx) >= abs(mn) else mn
    if normalize:
        rng = mx - mn
        if rng > 0:
            es = es / rng
    return es

def ssgsea_scores(mat, genes_idx, gene_sets, alpha=0.25):
    """signed max-deviation enrichment score on expression values (ssGSEA-style
    sensitivity engine; range normalization is NOT applied because it saturates
    scores for large gene sets)."""
    out = {}
    for name, mask in gene_sets.items():
        sc = np.empty(mat.shape[1])
        for j in range(mat.shape[1]):
            x = mat[:, j]
            order = np.argsort(-x, kind="mergesort")
            sc[j] = _walk_score(x[order], mask[order], alpha, normalize=False)
        out[name] = sc
    return pd.DataFrame(out)

def gsva_like_scores(mat, genes_idx, gene_sets, tau=1.0):
    """rank-ECDF + inverse-normal per gene, then weighted random walk per sample."""
    n = mat.shape[1]
    ranks = np.apply_along_axis(rankdata, 1, mat)      # per-gene ranks across samples
    z = norm.ppf((ranks - 0.5) / n)                    # gaussianized expression
    out = {}
    for name, mask in gene_sets.items():
        sc = np.empty(n)
        for j in range(n):
            x = z[:, j]
            order = np.argsort(-x, kind="mergesort")
            sc[j] = _walk_score(x[order], mask[order], tau, normalize=False)
        out[name] = sc
    return pd.DataFrame(out)

def set_mask(gene_index, genes):
    gi = pd.Index(gene_index)
    use = sorted(set(genes) & set(gi))
    return gi.isin(use), len(use)

# ================= partial correlation =================
def residualize(v, Z):
    Zd = np.column_stack([np.ones(len(v)), Z])
    beta, *_ = np.linalg.lstsq(Zd, v, rcond=None)
    return v - Zd @ beta

def partial_spearman(x, y, covars):
    """Spearman partial correlation via rank transform + OLS residualization.
    covars: list of arrays (each rank-transformed internally)."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([rankdata(c) for c in covars])
    ex, ey = residualize(rx, Z), residualize(ry, Z)
    r, _ = pearsonr(ex, ey)
    k = len(covars)
    n = len(x)
    df = n - 2 - k
    tstat = r * np.sqrt(df / max(1e-12, 1 - r**2))
    p = 2 * tdist.sf(abs(tstat), df)
    return r, p, n

def spearman(x, y):
    r, p = spearmanr(x, y)
    return r, p, len(x)

# ================= load bulk data =================
e134 = pd.read_pickle(os.path.join(CACHE, "GSE134697_vst.pkl"))
meta134 = pd.read_pickle(os.path.join(CACHE, "GSE134697_meta.pkl")).set_index("sample")
mg134 = pd.read_pickle(os.path.join(CACHE, "GSE134697_microglia_ssgsea.pkl"))
e638 = pd.read_pickle(os.path.join(CACHE, "GSE63808_expr_gene.pkl"))
dec638 = pd.read_pickle(os.path.join(CACHE, "GSE63808_deconv.pkl"))
orig638 = pd.read_pickle(os.path.join(CACHE, "GSE63808_orig_scores.pkl")).set_index("sample")

# align GSE63808 samples with deconv + original scores
common638 = e638.columns.intersection(dec638.index).intersection(orig638.index)
e638 = e638[common638]
dec638 = dec638.loc[common638]
orig638 = orig638.loc[common638]
print("GSE63808 aligned samples:", len(common638))

# ================= Part A: overlap report =================
shared_full = sorted(set(gs["LDAM_full"]) & set(gs["FER_full"]))
rows = []
def overlap_row(layer, ldam_used, fer_used):
    s = sorted(set(ldam_used) & set(fer_used))
    rows.append({
        "layer": layer,
        "n_LDAM_genes_used": len(ldam_used),
        "n_ferroptosis_genes_used": len(fer_used),
        "n_shared_genes": len(s),
        "pct_of_LDAM_set": round(100 * len(s) / max(1, len(ldam_used)), 2),
        "pct_of_ferroptosis_set": round(100 * len(s) / max(1, len(fer_used)), 2),
        "shared_genes": ";".join(s),
    })

overlap_row("gene_set_definition", gs["LDAM_full"], gs["FER_full"])
overlap_row("bulk_GSE134697_scored", sorted(set(gs["LDAM_full"]) & set(e134.index)),
            sorted(set(gs["FER_full"]) & set(e134.index)))
overlap_row("bulk_GSE63808_scored", sorted(set(gs["LDAM_full"]) & set(e638.index)),
            sorted(set(gs["FER_full"]) & set(e638.index)))

# single-cell gene universe (from h5ad var names, without loading full X yet)
import anndata as ad
from scipy import sparse
admg = ad.read_h5ad(os.path.join(BASE, "results", "58_trajectory", "microglia_dpt.h5ad"))
sc_genes = set(admg.var_names.str.upper())
overlap_row("sc_GSE190452_microglia_scored", sorted(set(gs["LDAM_full"]) & sc_genes),
            sorted(set(gs["FER_full"]) & sc_genes))
ov = pd.DataFrame(rows)
ov.to_csv(os.path.join(OUT, "overlap_report.tsv"), sep="\t", index=False)
print("\n== Part A overlap ==")
print(ov[["layer", "n_LDAM_genes_used", "n_ferroptosis_genes_used", "n_shared_genes",
          "pct_of_LDAM_set", "pct_of_ferroptosis_set"]].to_string(index=False))

# ================= score all bulk variants =================
def build_sets(gene_index):
    sets = {}
    counts = {}
    for name in ["LDAM_full", "FER_full", "LDAM_noOverlap", "FER_noOverlap", "FER_pro", "FER_anti"]:
        m, n_used = set_mask(gene_index, gs[name])
        sets[name] = m
        counts[name] = n_used
    return sets, counts

sets134, cnt134 = build_sets(e134.index)
sets638, cnt638 = build_sets(e638.index)
print("\nGSE134697 scored-set sizes:", cnt134)
print("GSE63808 scored-set sizes:", cnt638)

sc134_ss = ssgsea_scores(e134.values, e134.index, sets134)
sc134_gs = gsva_like_scores(e134.values, e134.index, sets134)
sc638_ss = ssgsea_scores(e638.values, e638.index, sets638)
sc638_gs = gsva_like_scores(e638.values, e638.index, sets638)
for df in (sc134_ss, sc134_gs, sc638_ss, sc638_gs):
    df["FER_net"] = df["FER_pro"] - df["FER_anti"]
    df["FER_pro_minus_anti_z"] = (df["FER_pro"] - df["FER_pro"].mean()) / df["FER_pro"].std() - \
                                 (df["FER_anti"] - df["FER_anti"].mean()) / df["FER_anti"].std()

# ---- validation of engines against saved R GSVA scores (GSE63808) ----
print("\n== engine validation vs saved R GSVA scores (GSE63808) ==")
for eng, df in [("ssgsea", sc638_ss), ("gsva_like", sc638_gs)]:
    for col, orig in [("LDAM_full", "LDAM"), ("FER_full", "Ferroptosis")]:
        r, p = spearmanr(df[col].values, orig638[orig].values)
        print(f"  {eng} {col}: rho vs R-GSVA = {r:.4f}")

# ================= Part B: marginal correlations =================
res_rows = []
def add(scope, cohort, layer, engine, xname, yname, r, p, n, note=""):
    res_rows.append(dict(scope=scope, cohort=cohort, layer=layer, engine=engine,
                         x=xname, y=yname, r=r, p=p, n=n, note=note))

pair_defs = [
    ("LDAM_full", "FER_full", "original_sets"),
    ("LDAM_noOverlap", "FER_noOverlap", "overlap_removed"),
    ("LDAM_full", "FER_pro", "LDAM_vs_pro"),
    ("LDAM_full", "FER_anti", "LDAM_vs_anti"),
    ("LDAM_full", "FER_net", "LDAM_vs_net"),
]

tissue134 = (meta134.loc[e134.columns, "tissue"] == "Hippocampus").astype(int).values
mg134_v = mg134.loc[[s.replace("-", ".") for s in e134.columns]].values \
    if not set(e134.columns) <= set(mg134.index) else mg134.loc[e134.columns].values

for eng, df134, df638 in [("ssgsea", sc134_ss, sc638_ss), ("gsva_like", sc134_gs, sc638_gs)]:
    for xn, yn, tag in pair_defs:
        r, p, n = spearman(df134[xn].values, df134[yn].values)
        add("marginal", "GSE134697", "bulk", eng, xn, yn, r, p, n, tag)
        r, p, n = spearman(df638[xn].values, df638[yn].values)
        add("marginal", "GSE63808", "bulk", eng, xn, yn, r, p, n, tag)

# ================= Part C: partial correlations (bulk) =================
for eng, df134, df638 in [("ssgsea", sc134_ss, sc638_ss), ("gsva_like", sc134_gs, sc638_gs)]:
    for xn, yn, tag in pair_defs:
        # GSE134697 | tissue identity
        r, p, n = partial_spearman(df134[xn].values, df134[yn].values, [tissue134])
        add("partial_tissue", "GSE134697", "bulk", eng, xn, yn, r, p, n, tag)
        # GSE134697 | microglia infiltration
        r, p, n = partial_spearman(df134[xn].values, df134[yn].values, [mg134_v])
        add("partial_microglia_infiltration", "GSE134697", "bulk", eng, xn, yn, r, p, n, tag)
        # GSE63808 | NNLS microglial proportion
        r, p, n = partial_spearman(df638[xn].values, df638[yn].values,
                                   [dec638["Microglia"].values])
        add("partial_microglia_proportion", "GSE63808", "bulk", eng, xn, yn, r, p, n, tag)

# also partial on the ORIGINAL saved R-GSVA scores (GSE63808) for direct comparability
r0, p0 = spearmanr(orig638["LDAM"].values, orig638["Ferroptosis"].values)
add("marginal", "GSE63808", "bulk", "R_GSVA_saved", "LDAM_full", "FER_full",
    float(r0), float(p0), len(orig638), "original_sets_saved_R_scores")
rp, pp, nn = partial_spearman(orig638["LDAM"].values, orig638["Ferroptosis"].values,
                              [dec638["Microglia"].values])
add("partial_microglia_proportion", "GSE63808", "bulk", "R_GSVA_saved", "LDAM_full",
    "FER_full", rp, pp, nn, "original_sets_saved_R_scores")

# ================= single-cell: GSE190452 microglia =================
import scanpy as sc
obs = admg.obs.copy()
var_upper = admg.var_names.str.upper()
X = admg.X
if sparse.issparse(X):
    X = X.toarray()
expr_sc = pd.DataFrame(X.T, index=var_upper.values)  # genes x cells (log-normalized)
expr_sc = expr_sc[~expr_sc.index.duplicated(keep="first")]

sets_sc, cnt_sc = build_sets(expr_sc.index)
print("\nsc scored-set sizes:", cnt_sc)

Xnp = expr_sc.values
# build one AnnData (cells x genes) and score every set with the same engine
# as the original pipeline (sc.tl.score_genes, ctrl_size = 50; sc1b_annotate.py)
adata_sc = sc.AnnData(X=np.asarray(Xnp.T), var=pd.DataFrame(index=expr_sc.index))
sc_scores = {}
for name, mask in sets_sc.items():
    genes_used = expr_sc.index[mask]
    sc.tl.score_genes(adata_sc, gene_list=list(genes_used), score_name=f"s_{name}",
                      ctrl_size=50, random_state=0)
    sc_scores[name] = adata_sc.obs[f"s_{name}"].values
scs = pd.DataFrame(sc_scores)
scs["FER_net"] = scs["FER_pro"] - scs["FER_anti"]

# sanity: correlation with stored pipeline scores
for mine, stored in [("LDAM_full", "LDAM_score"), ("FER_full", "Ferroptosis_score")]:
    r, p = spearmanr(scs[mine].values, obs[stored].values)
    print(f"  sc sanity {mine} vs stored {stored}: rho = {r:.4f}")

lncount = np.log(obs["total_counts"].values.astype(float))
lnfeat = np.log(obs["n_genes_by_counts"].values.astype(float))

for xn, yn, tag in pair_defs:
    r, p, n = spearman(scs[xn].values, scs[yn].values)
    add("marginal", "GSE190452_microglia", "single_cell", "scanpy_score_genes",
        xn, yn, r, p, n, tag)
    r, p, n = partial_spearman(scs[xn].values, scs[yn].values, [lncount, lnfeat])
    add("partial_nCount_nFeature", "GSE190452_microglia", "single_cell",
        "scanpy_score_genes", xn, yn, r, p, n, tag)

# donor-level aggregation (n = 8)
scs["donor"] = obs["sample"].values
donor = scs.groupby("donor")[["LDAM_full", "FER_full", "FER_pro", "FER_anti", "FER_net"]].mean()
cond = obs.drop_duplicates("sample").set_index("sample")["condition"]
donor["condition"] = cond.loc[donor.index]
for yn, tag in [("FER_full", "original_sets"), ("FER_net", "LDAM_vs_net")]:
    r, p, n = spearman(donor["LDAM_full"].values, donor[yn].values)
    add("marginal_donor_level", "GSE190452_microglia", "donor_pseudobulk",
        "mean_of_cell_scores", "LDAM_full", yn, r, p, n, tag)

# ================= save =================
res = pd.DataFrame(res_rows)
res.to_csv(os.path.join(CACHE, "all_correlations_raw.tsv"), sep="\t", index=False)

bulk = res[res["layer"] == "bulk"]
bulk.to_csv(os.path.join(OUT, "bulk_partial_correlations.tsv"), sep="\t", index=False)
scres = res[res["layer"].isin(["single_cell", "donor_pseudobulk"])]
scres.to_csv(os.path.join(OUT, "sc_partial_correlations.tsv"), sep="\t", index=False)

sc134_ss.to_pickle(os.path.join(CACHE, "scores134_ssgsea.pkl"))
sc134_gs.to_pickle(os.path.join(CACHE, "scores134_gsvalike.pkl"))
sc638_ss.to_pickle(os.path.join(CACHE, "scores638_ssgsea.pkl"))
sc638_gs.to_pickle(os.path.join(CACHE, "scores638_gsvalike.pkl"))
scs.drop(columns=["donor"]).to_pickle(os.path.join(CACHE, "scores_sc.pkl"))
obs[["sample", "condition", "total_counts", "n_genes_by_counts"]].to_pickle(
    os.path.join(CACHE, "sc_obs.pkl"))
donor.to_pickle(os.path.join(CACHE, "sc_donor.pkl"))

print("\n== key numbers (ssgsea engine) ==")
key = res[(res["engine"] == "ssgsea") & (res["y"].isin(["FER_full", "FER_net"]))]
print(key.to_string(index=False))
print("\np70b done.")
