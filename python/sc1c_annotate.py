# sc1c: annotate cell types by canonical markers, score LDAM + ferroptosis, save final h5ads
import os
import scanpy as sc
import pandas as pd
import numpy as np

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")

adata = sc.read_h5ad(os.path.join(OUT, "gse190452_embedded.h5ad"))
print("loaded", adata.shape, flush=True)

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
    sc.tl.score_genes(adata, g, score_name=f"mk_{ct}", ctrl_size=50)

cols = [f"mk_{c}" for c in markers]
cl_scores = adata.obs.groupby("leiden", observed=True)[cols].mean()
cl2ct = {}
for cl in cl_scores.index:
    s = cl_scores.loc[cl].sort_values(ascending=False)
    cl2ct[cl] = s.index[0].replace("mk_", "") if s.iloc[0] > 0 else "Other"
adata.obs["celltype"] = adata.obs["leiden"].map(cl2ct)
print(adata.obs["celltype"].value_counts(), flush=True)
print(pd.crosstab(adata.obs["celltype"], adata.obs["condition"]), flush=True)
cl_scores.round(3).to_csv(os.path.join(OUT, "cluster_marker_scores.csv"))

ldam = [g.strip() for g in open(os.path.join(BASE, "genesets", "LDAM_geneset.txt"), encoding="utf-8") if g.strip()]
ldam_use = [g for g in ldam if g in adata.var_names]
print(f"LDAM genes: {len(ldam)} total, {len(ldam_use)} present", flush=True)
sc.tl.score_genes(adata, ldam_use, score_name="LDAM_score", ctrl_size=50)

ferr = [g.strip() for g in open(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"), encoding="utf-8") if g.strip()]
ferr_use = [g for g in ferr if g in adata.var_names]
print(f"Ferroptosis genes: {len(ferr)} total, {len(ferr_use)} present", flush=True)
sc.tl.score_genes(adata, ferr_use, score_name="Ferroptosis_score", ctrl_size=50)

adata.obs[["sample", "condition", "leiden", "celltype", "LDAM_score", "Ferroptosis_score",
           "n_genes_by_counts", "total_counts", "pct_counts_mt"]].to_csv(os.path.join(OUT, "cell_annotations.csv"))
adata.write_h5ad(os.path.join(OUT, "gse190452_annotated.h5ad"))

mg = adata[adata.obs["celltype"] == "Microglia"].copy()
print("microglia", mg.shape, flush=True)
print(pd.crosstab(mg.obs["sample"], mg.obs["condition"]), flush=True)
mg.write_h5ad(os.path.join(OUT, "gse190452_microglia.h5ad"))
print("done", flush=True)
