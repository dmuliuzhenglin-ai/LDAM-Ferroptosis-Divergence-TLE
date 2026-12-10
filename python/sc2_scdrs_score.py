# sc2+sc3: build .gs from MAGMA-style Z scores (replicating `scdrs munge-gs` top-1000, zscore weight),
# then scdrs.preprocess + scdrs.score_cell (n_ctrl=1000) on full object + microglia subset
import os
import numpy as np
import pandas as pd
import scanpy as sc
import scdrs

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")
TRAIT = "ILAE2018_allEpilepsy"

# ---- 1. munge-gs replication ----
magma = pd.read_csv(os.path.join(BASE, "results", "41_MAGMA", "all_genes_results.csv.gz"))
print("MAGMA cols:", magma.columns.tolist(), magma.shape, flush=True)
zcol = "Z" if "Z" in magma.columns else [c for c in magma.columns if c.upper() == "Z"][0]
scol = "symbol" if "symbol" in magma.columns else [c for c in magma.columns if c.lower() in ("symbol", "gene")][0]
df = magma[[scol, zcol]].dropna().drop_duplicates(subset=scol)
df = df.sort_values(zcol, ascending=False)
df.columns = ["GENE", TRAIT]
# record full zscore table (munge-gs input format)
df.to_csv(os.path.join(OUT, "ILAE2018_zscore_input.tsv"), sep="\t", index=False)
gs = df.head(1000).copy()  # top-1000, weight = zscore (munge-gs --weight zscore --n-max 1000)
gs.to_csv(os.path.join(OUT, "ILAE2018_top1000.gs"), sep="\t", index=False)
print(f".gs: {len(gs)} genes, Z range {gs[TRAIT].min():.3f}..{gs[TRAIT].max():.3f}", flush=True)

# ---- 2. scoring function ----
def run_scdrs(h5ad_path, tag):
    adata = sc.read_h5ad(h5ad_path)
    # covariates per scDRS docs
    cov = adata.obs[["total_counts", "n_genes_by_counts", "pct_counts_mt"]].copy()
    cov.columns = ["total_counts", "n_genes", "pct_mito"]
    scdrs.preprocess(adata, cov=cov)
    gene_list = [g for g in gs["GENE"] if g in adata.var_names]
    gene_weight = np.array([gs.set_index("GENE").loc[g, TRAIT] for g in gene_list])
    print(f"{tag}: {adata.shape[0]} cells, {len(gene_list)}/1000 gs genes present", flush=True)
    df_res = scdrs.score_cell(
        adata, gene_list, gene_weight=gene_weight,
        ctrl_match_key="mean_var", n_ctrl=1000, n_genebin=200,
        weight_opt="vs", return_ctrl_norm_score=True, random_seed=0, verbose=False,
    )
    if isinstance(df_res, tuple):
        df_score, df_full = df_res
    else:
        df_score = df_res
        ctrl_cols = [c for c in df_score.columns if str(c).startswith("ctrl_norm_score")]
        df_full = df_score[ctrl_cols].copy()
        df_score = df_score[[c for c in df_score.columns if c not in ctrl_cols]].copy()
    df_score.index.name = "cell"
    df_score.to_csv(os.path.join(OUT, f"{tag}.{TRAIT}.score.gz"), sep="\t", compression="gzip")
    df_full.index.name = "cell"
    df_full.to_csv(os.path.join(OUT, f"{tag}.{TRAIT}.full_score.gz"), sep="\t", compression="gzip")
    df_score[["norm_score"]].rename(columns={"norm_score": "scdrs_norm_score"}).to_csv(
        os.path.join(OUT, f"{tag}.{TRAIT}.norm_score.csv"))
    print(f"{tag}: done. cols={df_score.columns.tolist()}", flush=True)
    return df_score

import sys
which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("all", "microglia"):
    run_scdrs(os.path.join(OUT, "gse190452_microglia.h5ad"), "microglia")
if which in ("all", "full"):
    run_scdrs(os.path.join(OUT, "gse190452_annotated.h5ad"), "full")
if which == "full_by_sample":
    # chunked: score per sample to stay within time limits, then combine
    adata = sc.read_h5ad(os.path.join(OUT, "gse190452_annotated.h5ad"))
    samples = adata.obs["sample"].unique().tolist()
    for i, s in enumerate(samples):
        sub_path = os.path.join(OUT, f"_tmp_full_{s}.h5ad")
        if not os.path.exists(sub_path):
            adata[adata.obs["sample"] == s].copy().write_h5ad(sub_path)
    print("tmp subsets written:", len(samples), flush=True)
if which.startswith("full_sample_"):
    s = which.replace("full_sample_", "")
    run_scdrs(os.path.join(OUT, f"_tmp_full_{s}.h5ad"), f"full_sample_{s}")
if which == "full_combine":
    samples = [f.replace(f".{TRAIT}.score.gz", "").replace("full_sample_", "")
               for f in os.listdir(OUT) if f.startswith(f"full_sample_") and f.endswith(f".{TRAIT}.score.gz")]
    print("combining samples:", samples, flush=True)
    dfs = [pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.score.gz"), sep="\t", index_col=0) for s in samples]
    pd.concat(dfs).to_csv(os.path.join(OUT, f"full.{TRAIT}.score.gz"), sep="\t", compression="gzip")
    dff = [pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.full_score.gz"), sep="\t", index_col=0) for s in samples]
    pd.concat(dff).to_csv(os.path.join(OUT, f"full.{TRAIT}.full_score.gz"), sep="\t", compression="gzip")
    ns = pd.concat([pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.norm_score.csv"), index_col=0) for s in samples])
    ns.to_csv(os.path.join(OUT, f"full.{TRAIT}.norm_score.csv"))
    print("combined:", sum(len(d) for d in dfs), "cells", flush=True)
print("ALL DONE", flush=True)
