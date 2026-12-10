"""A1/A2: scDRS replication with ILAE2023 MAGMA gene P values (3 phenotypes).
Reuses the preprocessed GSE190452 object + SCDRS_PARAM from results/43_scDRS.
Per-sample scoring -> combine -> cell-type association (same stats as sc4_downstream).
"""
import os, sys, pickle
import numpy as np
import pandas as pd
import scanpy as sc
import scdrs
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
SRC = os.path.join(BASE, "results", "43_scDRS")
OUT = os.path.join(BASE, "results", "52_ILAE2023_scDRS")
os.makedirs(OUT, exist_ok=True)
MAG = os.path.join(BASE, "results", "51_ILAE2023_MAGMA")
TRAITS = {"ILAE3_allEpilepsy": "all_epilepsy", "ILAE3_focalEpilepsy": "focal_epilepsy", "ILAE3_focalHS": "focal_HS"}

PRE = os.path.join(SRC, "gse190452_annotated.scdrs_pre.h5ad")
PARAM = os.path.join(SRC, "scdrs_param.pkl")

for trait, ph in TRAITS.items():
    if os.path.exists(os.path.join(OUT, f"downstream_celltype_association_{trait}.csv")):
        print(trait, "already done, skip", flush=True)
        continue
    magma = pd.read_csv(os.path.join(MAG, ph, "all_genes_results.csv.gz"))
    df = magma[["symbol", "Zg"]].dropna().drop_duplicates(subset="symbol")
    df = df.sort_values("Zg", ascending=False)
    df.columns = ["GENE", trait]
    gs = df.head(1000).copy()
    gs.to_csv(os.path.join(OUT, f"{trait}_top1000.gs"), sep="\t", index=False)

    adata = sc.read_h5ad(PRE)
    with open(PARAM, "rb") as f:
        adata.uns["SCDRS_PARAM"] = pickle.load(f)
    gene_list = [g for g in gs["GENE"] if g in adata.var_names]
    wtab = gs.set_index("GENE")[trait]
    gene_weight = np.array([wtab[g] for g in gene_list])
    print(f"{trait}: {adata.shape[0]} cells, {len(gene_list)}/1000 genes", flush=True)

    parts = []
    for sample in adata.obs["sample"].unique():
        sub = adata[adata.obs["sample"] == sample].copy()
        df_res = scdrs.score_cell(
            sub, gene_list, gene_weight=gene_weight,
            ctrl_match_key="mean_var", n_ctrl=1000, n_genebin=200,
            weight_opt="vs", return_ctrl_norm_score=False, random_seed=0, verbose=False)
        parts.append(df_res[["norm_score", "mc_pval", "pval"]])
        print(f"  {sample}: {sub.shape[0]} cells", flush=True)
    score = pd.concat(parts)
    score.index.name = "cell"
    score.to_csv(os.path.join(OUT, f"full.{trait}.score.gz"), sep="\t", compression="gzip")

    ann = pd.read_csv(os.path.join(SRC, "cell_annotations.csv"), index_col=0)
    d = ann.join(score[["norm_score"]])
    d = d.dropna(subset=["norm_score"])
    rows = []
    for ct in sorted(d["celltype"].unique()):
        a = d.loc[d["celltype"] == ct, "norm_score"]
        b = d.loc[d["celltype"] != ct, "norm_score"]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        p1 = p / 2 if t > 0 else 1 - p / 2
        rows.append(dict(celltype=ct, n=len(a), mean_norm=a.mean(), mean_rest=b.mean(),
                         diff=a.mean() - b.mean(), tstat=t, pval_one=p1))
    ct_df = pd.DataFrame(rows)
    ct_df["fdr"] = multipletests(ct_df["pval_one"], method="fdr_bh")[1]
    ct_df.to_csv(os.path.join(OUT, f"downstream_celltype_association_{trait}.csv"), index=False)
    print(ct_df.round(4).to_string(index=False), flush=True)

    # microglia HTLE vs control
    mg = d[d["celltype"] == "Microglia"]
    h = mg.loc[mg["condition"] == "HTLE", "norm_score"]; c = mg.loc[mg["condition"] == "Control", "norm_score"]
    t, p = stats.ttest_ind(h, c, equal_var=False)
    pb = mg.groupby(["sample", "condition"])["norm_score"].mean().reset_index()
    tpb, ppb = stats.ttest_ind(pb.loc[pb.condition == "HTLE", "norm_score"],
                               pb.loc[pb.condition == "Control", "norm_score"], equal_var=False)
    pd.DataFrame([dict(trait=trait, n_htle=len(h), n_ctrl=len(c), mean_htle=h.mean(), mean_ctrl=c.mean(),
                       cell_t=t, cell_p=p, pseudobulk_t=tpb, pseudobulk_p=ppb)]).to_csv(
        os.path.join(OUT, f"downstream_microglia_condition_{trait}.csv"), index=False)
    print(f"{trait} microglia HTLE vs ctrl: cell_p={p:.4g} pb_p={ppb:.4g}", flush=True)
    del adata
print("A12_SCDRS_DONE", flush=True)
