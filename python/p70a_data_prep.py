# -*- coding: utf-8 -*-
"""
p70a: data preparation for the M2 re-analysis (LDAM-ferroptosis axis).
Builds:
  - gene sets: LDAM, Ferroptosis(1301), overlap, overlap-removed variants,
    FerrDb driver/suppressor directional subsets (within the 1301 set)
  - bulk expression matrices: GSE134697 (vst), GSE63808 (log2 gene-level)
  - covariates: GSE134697 tissue + microglia ssGSEA infiltration;
    GSE63808 NNLS microglial proportion
Outputs cached matrices into results/70_reanalysis_ferroptosis/cache/.
"""
import os, gzip, io
import numpy as np
import pandas as pd

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT  = os.path.join(BASE, "results", "70_reanalysis_ferroptosis")
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

def read_genes(p):
    return [g.strip() for g in open(p, encoding="utf-8") if g.strip()]

LDAM = read_genes(os.path.join(BASE, "genesets", "LDAM_geneset.txt"))
FER  = read_genes(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"))
ldam_set, fer_set = set(LDAM), set(FER)
shared = sorted(ldam_set & fer_set)

# ---- FerrDb directional annotation ----
drv = pd.read_csv(os.path.join(BASE, "genesets", "ferrdb", "driver.csv"))
sup = pd.read_csv(os.path.join(BASE, "genesets", "ferrdb", "suppressor.csv"))
mrk = pd.read_csv(os.path.join(BASE, "genesets", "ferrdb", "marker.csv"))
drv_g = set(drv["Symbol_or_reported_abbr"].astype(str).str.strip().str.upper())
sup_g = set(sup["Symbol"].astype(str).str.strip().str.upper())
mrk_g = set(mrk["Symbol"].astype(str).str.strip().str.upper())
dual = sorted(drv_g & sup_g)
# primary directional sets: within the manuscript's 1301-gene ferroptosis set;
# dual-annotated genes excluded from both (conservative)
fer_up = {g.upper() for g in fer_set}
pro  = sorted((fer_up & drv_g) - sup_g)
anti = sorted((fer_up & sup_g) - drv_g)
both_excluded = sorted(fer_up & drv_g & sup_g)
unannotated = sorted(fer_up - drv_g - sup_g)

gs = {
    "LDAM_full": sorted(ldam_set),
    "FER_full": sorted(fer_set),
    "LDAM_noOverlap": sorted(ldam_set - fer_set),
    "FER_noOverlap": sorted(fer_set - ldam_set),
    "FER_pro": pro,
    "FER_anti": anti,
}
pd.to_pickle(gs, os.path.join(CACHE, "genesets.pkl"))

meta_rows = [
    ("LDAM_full", len(gs["LDAM_full"]), ""),
    ("FER_full", len(gs["FER_full"]), ""),
    ("shared_LDAM_and_FER", len(shared), ";".join(shared)),
    ("FER_pro_driver_within_FER", len(pro), ""),
    ("FER_anti_suppressor_within_FER", len(anti), ""),
    ("FER_dual_driver_and_suppressor_excluded", len(both_excluded), ";".join(both_excluded)),
    ("FER_unannotated_in_FerrDb_driver_suppressor", len(unannotated), ""),
    ("FerrDb_driver_total", len(drv_g), ""),
    ("FerrDb_suppressor_total", len(sup_g), ""),
    ("FerrDb_marker_total", len(mrk_g), ""),
]
pd.DataFrame(meta_rows, columns=["item", "n", "genes"]).to_csv(
    os.path.join(CACHE, "geneset_meta.tsv"), sep="\t", index=False)

print("== gene sets ==")
for k, v in gs.items():
    print(f"  {k}: {len(v)}")
print(f"  shared: {len(shared)} -> {shared}")
print(f"  dual-annotated excluded: {both_excluded}")

# ---- GSE134697 vst matrix ----
e1 = pd.read_csv(os.path.join(BASE, "results", "01_GSE134697_vst_normalized.csv"), index_col=0)
e1.index = e1.index.astype(str).str.upper()
e1 = e1[~e1.index.duplicated(keep="first")]
meta1 = pd.read_csv(os.path.join(BASE, "results", "01_GSE134697_sample_meta.csv"))
meta1["sample"] = meta1["sample"].str.replace("-", ".", regex=False)
e1.to_pickle(os.path.join(CACHE, "GSE134697_vst.pkl"))
meta1.to_pickle(os.path.join(CACHE, "GSE134697_meta.pkl"))
print("GSE134697:", e1.shape, "meta:", meta1.shape, meta1["tissue"].value_counts().to_dict())

# microglia infiltration score (ssGSEA immune, GSE134697)
imm = pd.read_csv(os.path.join(BASE, "results", "05_ssGSEA_immune_scores.csv", ), index_col=0)
mg134 = imm.loc["Microglia"]
mg134.index = mg134.index.astype(str)
mg134.to_pickle(os.path.join(CACHE, "GSE134697_microglia_ssgsea.pkl"))
print("GSE134697 microglia infiltration score: n =", mg134.shape[0])

# ---- GSE63808 series matrix -> log2 gene-level ----
with gzip.open(os.path.join(BASE, "GSE63808", "GSE63808_series_matrix.txt.gz"), "rt", errors="replace") as f:
    lines = f.read().splitlines()
begin = lines.index('"!series_matrix_table_begin"') if '"!series_matrix_table_begin"' in lines else \
        [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")][0]
end = [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_end")][0]
tbl = pd.read_csv(io.StringIO("\n".join(lines[begin + 1:end])), sep="\t", index_col=0)
tbl.index = tbl.index.str.strip('"')
tbl.columns = tbl.columns.str.strip('"')
expr = tbl.apply(pd.to_numeric, errors="coerce")
print("GSE63808 probes x samples:", expr.shape, "max:", np.nanmax(expr.values))
if np.nanmax(expr.values) > 100:
    expr = np.log2(expr + 1)
    print("  log2(x+1) applied")

# GPL6947 annotation
with gzip.open(os.path.join(BASE, "GSE63808", "GPL6947.annot.gz"), "rt", errors="replace") as f:
    alines = f.read().splitlines()
hdr_i = [i for i, l in enumerate(alines) if l.startswith("ID\t") or l.startswith('"ID"\t')][0]
# find end (annotation tables usually run to EOF or a terminator)
gpl = pd.read_csv(io.StringIO("\n".join(alines[hdr_i:])), sep="\t", dtype=str, quoting=3)
sym_col = [c for c in gpl.columns if "symbol" in c.lower()][0]
id_col = [c for c in gpl.columns if c.strip('"').upper() == "ID"][0]
gpl[id_col] = gpl[id_col].str.strip('"')
syms = gpl.set_index(id_col)[sym_col].str.split(" /// ").str[0].str.strip()
expr["sym"] = expr.index.map(syms)
expr = expr.dropna(subset=["sym"])
expr = expr[expr["sym"] != ""]
expr_gene = expr.groupby("sym").mean(numeric_only=True)
expr_gene.index = expr_gene.index.str.upper()
expr_gene.to_pickle(os.path.join(CACHE, "GSE63808_expr_gene.pkl"))
print("GSE63808 gene-level:", expr_gene.shape)

# ---- GSE63808 deconvolution microglial proportion ----
dec = pd.read_csv(os.path.join(BASE, "results", "63_deconv", "deconv_proportions.csv"))
dec = dec.set_index("sample")
dec.to_pickle(os.path.join(CACHE, "GSE63808_deconv.pkl"))
print("deconv:", dec.shape, list(dec.columns))

# saved original ssGSEA scores (for implementation validation)
orig63808 = pd.read_csv(os.path.join(BASE, "results", "03_GSE63808_ssGSEA_scores.csv"))
orig63808.to_pickle(os.path.join(CACHE, "GSE63808_orig_scores.pkl"))
print("saved original GSE63808 scores:", orig63808.shape)
print("p70a done.")
