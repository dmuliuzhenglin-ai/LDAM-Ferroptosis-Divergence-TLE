# sc2b: preprocess full object ONCE (gene bins consistent), save; score per-sample subsets of it
import os, sys
import numpy as np
import pandas as pd
import scanpy as sc
import scdrs

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")
TRAIT = "ILAE2018_allEpilepsy"
PRE = os.path.join(OUT, "gse190452_annotated.scdrs_pre.h5ad")

mode = sys.argv[1]

if mode == "preprocess":
    adata = sc.read_h5ad(os.path.join(OUT, "gse190452_annotated.h5ad"))
    cov = adata.obs[["total_counts", "n_genes_by_counts", "pct_counts_mt"]].copy()
    cov.columns = ["total_counts", "n_genes", "pct_mito"]
    scdrs.pp.preprocess(adata, cov=cov)
    import pickle
    with open(os.path.join(OUT, "scdrs_param.pkl"), "wb") as f:
        pickle.dump(adata.uns["SCDRS_PARAM"], f)
    del adata.uns["SCDRS_PARAM"]
    adata.write_h5ad(PRE)
    print("preprocessed full saved", adata.shape, flush=True)

elif mode.startswith("score_"):
    sample = mode.replace("score_", "")
    adata = sc.read_h5ad(PRE)
    import pickle
    with open(os.path.join(OUT, "scdrs_param.pkl"), "rb") as f:
        adata.uns["SCDRS_PARAM"] = pickle.load(f)
    adata = adata[adata.obs["sample"] == sample].copy()
    gs = pd.read_csv(os.path.join(OUT, "ILAE2018_top1000.gs"), sep="\t")
    gene_list = [g for g in gs["GENE"] if g in adata.var_names]
    gene_weight = np.array([gs.set_index("GENE").loc[g, TRAIT] for g in gene_list])
    df_res = scdrs.score_cell(
        adata, gene_list, gene_weight=gene_weight,
        ctrl_match_key="mean_var", n_ctrl=1000, n_genebin=200,
        weight_opt="vs", return_ctrl_norm_score=True, random_seed=0, verbose=False,
    )
    ctrl_cols = [c for c in df_res.columns if str(c).startswith("ctrl_norm_score")]
    df_full = df_res[ctrl_cols].copy()
    df_score = df_res[[c for c in df_res.columns if c not in ctrl_cols]].copy()
    df_score.index.name = "cell"; df_full.index.name = "cell"
    df_score.to_csv(os.path.join(OUT, f"full_sample_{sample}.{TRAIT}.score.gz"), sep="\t", compression="gzip")
    df_full.to_csv(os.path.join(OUT, f"full_sample_{sample}.{TRAIT}.full_score.gz"), sep="\t", compression="gzip")
    df_score[["norm_score"]].rename(columns={"norm_score": "scdrs_norm_score"}).to_csv(
        os.path.join(OUT, f"full_sample_{sample}.{TRAIT}.norm_score.csv"))
    print(f"{sample}: {adata.shape[0]} cells scored, {len(gene_list)} genes", flush=True)

elif mode == "combine":
    samples = sorted(f.replace(f".{TRAIT}.score.gz", "").replace("full_sample_", "")
                     for f in os.listdir(OUT) if f.startswith("full_sample_") and f.endswith(f".{TRAIT}.score.gz"))
    print("combining:", samples, flush=True)
    dfs = [pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.score.gz"), sep="\t", index_col=0) for s in samples]
    pd.concat(dfs).to_csv(os.path.join(OUT, f"full.{TRAIT}.score.gz"), sep="\t", compression="gzip")
    dff = [pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.full_score.gz"), sep="\t", index_col=0) for s in samples]
    pd.concat(dff).to_csv(os.path.join(OUT, f"full.{TRAIT}.full_score.gz"), sep="\t", compression="gzip")
    ns = pd.concat([pd.read_csv(os.path.join(OUT, f"full_sample_{s}.{TRAIT}.norm_score.csv"), index_col=0) for s in samples])
    ns.to_csv(os.path.join(OUT, f"full.{TRAIT}.norm_score.csv"))
    print("combined:", sum(len(d) for d in dfs), "cells", flush=True)
