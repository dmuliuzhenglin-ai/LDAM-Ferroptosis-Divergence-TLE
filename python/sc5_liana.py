# sc5: liana rank_aggregate per condition on full snRNA object
import os, sys, time
import scanpy as sc
import pandas as pd
import numpy as np
import liana as li

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "48_liana")
os.makedirs(OUT, exist_ok=True)
SCDRS = os.path.join(BASE, "results", "43_scDRS")

cond = sys.argv[1]  # HTLE or Control
out_csv = os.path.join(OUT, f"liana_rank_aggregate_{cond}.csv")
if os.path.exists(out_csv):
    print("exists, skip", out_csv); sys.exit(0)

adata = sc.read_h5ad(os.path.join(SCDRS, "gse190452_annotated.h5ad"))
adata = adata[adata.obs["condition"] == cond].copy()
print(cond, adata.shape, flush=True)

t0 = time.time()
li.mt.rank_aggregate(
    adata,
    groupby="celltype",
    expr_prop=0.1,
    min_cells=10,
    n_perms=100,
    use_raw=False,
    verbose=True,
)
res = adata.uns["liana_res"]
res.to_csv(out_csv, index=False)
print(f"{cond}: {res.shape[0]} interactions, {time.time()-t0:.0f}s -> {out_csv}", flush=True)
