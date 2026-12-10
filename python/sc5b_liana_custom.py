# sc5b: liana per condition with consensus resource + custom LGALS3 glycan-binding receptor pairs
import os, sys, time
import scanpy as sc
import pandas as pd
import liana as li

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "48_liana")
SCDRS = os.path.join(BASE, "results", "43_scDRS")

cond = sys.argv[1]
out_csv = os.path.join(OUT, f"liana_rank_aggregate_custom_{cond}.csv")
if os.path.exists(out_csv):
    print("exists, skip"); sys.exit(0)

res = li.resource.select_resource("consensus")
# custom LGALS3 pairs from prior CellChat galectin-3 glycan-binding annotation (results/22_*)
custom = pd.DataFrame({"ligand": ["LGALS3"] * 7,
                       "receptor": ["PTPRC", "ITGB2", "TREM2", "MERTK", "CD44", "ITGAM", "LAG3"]})
res2 = pd.concat([res, custom]).drop_duplicates().reset_index(drop=True)
print("resource:", res.shape[0], "->", res2.shape[0], flush=True)

adata = sc.read_h5ad(os.path.join(SCDRS, "gse190452_annotated.h5ad"))
adata = adata[adata.obs["condition"] == cond].copy()
t0 = time.time()
li.mt.rank_aggregate(adata, groupby="celltype", resource=res2, expr_prop=0.1,
                     min_cells=10, n_perms=100, use_raw=False, verbose=False)
adata.uns["liana_res"].to_csv(out_csv, index=False)
print(f"{cond}: {adata.uns['liana_res'].shape[0]} rows, {time.time()-t0:.0f}s", flush=True)
