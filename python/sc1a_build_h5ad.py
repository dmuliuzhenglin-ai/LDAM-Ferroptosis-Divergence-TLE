# sc1a: build full snRNA h5ad (all cell types) from GSE190452 raw 10X matrices
import os, glob, gzip
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
from scipy import io as sio
from scipy.sparse import csr_matrix

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
RAW = os.path.join(BASE, "data", "GSE190452_RAW")
OUT = os.path.join(BASE, "results", "43_scDRS")
os.makedirs(OUT, exist_ok=True)

samples = sorted(set(os.path.basename(f).rsplit("_", 1)[0] for f in glob.glob(os.path.join(RAW, "*.mtx.gz"))))
adatas = []
for s in samples:
    mtx = sio.mmread(gzip.open(os.path.join(RAW, s + "_matrix.mtx.gz"))).tocsr().T  # cells x genes
    feats = pd.read_csv(os.path.join(RAW, s + "_features.tsv.gz"), sep="\t", header=None, compression="gzip")
    bcs = pd.read_csv(os.path.join(RAW, s + "_barcodes.tsv.gz"), sep="\t", header=None, compression="gzip")
    a = ad.AnnData(X=mtx.astype(np.float32))
    a.var_names = feats[1].astype(str).values  # gene symbols
    a.obs_names = [s + "_" + b for b in bcs[0].astype(str).values]
    a.obs["sample"] = s
    a.obs["condition"] = "HTLE" if "TLE" in s else "Control"
    a.var_names_make_unique()
    adatas.append(a)
    print(s, a.shape, a.obs["condition"].iloc[0])

adata = ad.concat(adatas, join="outer", fill_value=0)
adata.var_names_make_unique()
print("merged", adata.shape)

# QC
adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
sc.pp.filter_cells(adata, min_genes=200)
adata = adata[(adata.obs["n_genes_by_counts"] <= 6000) & (adata.obs["pct_counts_mt"] <= 15)].copy()
sc.pp.filter_genes(adata, min_cells=3)
print("after QC", adata.shape)

adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.write_h5ad(os.path.join(OUT, "gse190452_full_norm.h5ad"))
print("saved", os.path.join(OUT, "gse190452_full_norm.h5ad"))
