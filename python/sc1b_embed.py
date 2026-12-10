# sc1b: embed (HVG-only PCA -> neighbors -> UMAP -> leiden), save checkpoint
import os
import scanpy as sc
import numpy as np

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")

adata = sc.read_h5ad(os.path.join(OUT, "gse190452_full_norm.h5ad"))
print("loaded", adata.shape, flush=True)

sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat", batch_key="sample")
hvg = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(hvg, max_value=10)
sc.tl.pca(hvg, n_comps=50)
adata.obsm["X_pca"] = hvg.obsm["X_pca"]
del hvg
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=0.8, key_added="leiden", flavor="igraph", n_iterations=2, directed=False)
print("clusters:", adata.obs["leiden"].nunique(), flush=True)
adata.write_h5ad(os.path.join(OUT, "gse190452_embedded.h5ad"))
print("saved embedded", flush=True)
