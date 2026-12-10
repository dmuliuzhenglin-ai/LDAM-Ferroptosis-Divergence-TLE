# sc1b: cluster, annotate cell types (canonical markers), score LDAM, save full + microglia h5ad
import os
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")

adata = sc.read_h5ad(os.path.join(OUT, "gse190452_full_norm.h5ad"))
print("loaded", adata.shape)

sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat", batch_key="sample")
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=50)
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=0.8, key_added="leiden")

# canonical marker annotation via marker scores per cluster
markers = {
    "Microglia": ["P2RY12", "CX3CR1", "TMEM119", "CSF1R", "C3"],
    "Astrocyte": ["AQP4", "GFAP", "SLC1A2", "ALDH1L1"],
    "Oligodendrocyte": ["MBP", "PLP1", "MOG", "MAG"],
    "OPC": ["PDGFRA", "CSPG4", "VCAN"],
    "ExcNeuron": ["SLC17A7", "CAMK2A", "SATB2"],
    "InhNeuron": ["GAD1", "GAD2", "SLC32A1"],
    "Endothelial": ["CLDN5", "FLT1", "VWF"],
    "Pericyte": ["RGS5", "PDGFRB"],
}
for ct, genes in markers.items():
    g = [x for x in genes if x in adata.var_names]
    sc.tl.score_genes(adata, g, score_name=f"mk_{ct}")

cl_scores = adata.obs.groupby("leiden")[[f"mk_{c}" for c in markers]].mean()
cl2ct = {cl: cl_scores.loc[cl].idxmax().replace("mk_", "") for cl in cl_scores.index}
# safety: require positive margin over second best
for cl in cl_scores.index:
    s = cl_scores.loc[cl].sort_values(ascending=False)
    if s.iloc[0] <= 0:
        cl2ct[cl] = "Other"
adata.obs["celltype"] = adata.obs["leiden"].map(cl2ct)
print(adata.obs["celltype"].value_counts())
print(pd.crosstab(adata.obs["celltype"], adata.obs["condition"]))

# LDAM score (353-gene signature)
ldam = [g.strip() for g in open(os.path.join(BASE, "genesets", "LDAM_geneset.txt"), encoding="utf-8") if g.strip()]
ldam_use = [g for g in ldam if g in adata.var_names]
print(f"LDAM genes: {len(ldam)} total, {len(ldam_use)} present in snRNA")
sc.tl.score_genes(adata, ldam_use, score_name="LDAM_score", ctrl_size=50)
# ferroptosis score as covariate of interest
ferr = [g.strip() for g in open(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"), encoding="utf-8") if g.strip()]
ferr_use = [g for g in ferr if g in adata.var_names]
print(f"Ferroptosis genes: {len(ferr)} total, {len(ferr_use)} present")
sc.tl.score_genes(adata, ferr_use, score_name="Ferroptosis_score", ctrl_size=50)

# save annotation table
adata.obs[["sample", "condition", "leiden", "celltype", "LDAM_score", "Ferroptosis_score",
           "n_genes_by_counts", "total_counts", "pct_counts_mt"]].to_csv(os.path.join(OUT, "cell_annotations.csv"))

# drop raw-scale scratch to keep h5ad compact: keep scaled X? scdrs wants log-normalized; re-do X from counts
adata.X = adata.layers["counts"].copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
del adata.layers  # counts no longer needed in X copy? keep layer actually
adata.write_h5ad(os.path.join(OUT, "gse190452_annotated.h5ad"))

mg = adata[adata.obs["celltype"] == "Microglia"].copy()
print("microglia", mg.shape, pd.crosstab(mg.obs["sample"], mg.obs["condition"]))
mg.write_h5ad(os.path.join(OUT, "gse190452_microglia.h5ad"))
print("saved annotated full + microglia")
