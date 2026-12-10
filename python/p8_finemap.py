"""C7: approximate Bayesian fine-mapping (Wakefield ABF) of LDAM / ferroptosis gene loci.
For each gene in a set, window = gene body +/- 500 kb; per-SNP ABF with W=0.21 (case-control);
posterior probabilities -> 95% credible set. No LD needed (marginal ABF, single-causal-variant).
Usage: python p8_finemap.py <gwas_path> <outdir> <label>
Works with ILAE2018 METAL gz (Weight/Zscore) and ILAE2023 tbl (Effective_N/Z-score).
"""
import os, sys
import numpy as np, pandas as pd

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
GWASD = os.path.join(BASE, "data", "gwas")
WIN = 500000
W = 0.21  # Wakefield prior sd for case-control

gwas_path, outdir, label = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)

genes = pd.read_csv(os.path.join(GWASD, "genes_hg19_refGene.csv"))
sets = {
    "LDAM": pd.read_csv(os.path.join(BASE, "genesets", "LDAM_geneset.txt"), header=None)[0].str.strip().tolist(),
    "Ferroptosis": pd.read_csv(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"), header=None)[0].str.strip().tolist(),
}
target = sorted(set(sets["LDAM"]) | set(sets["Ferroptosis"]))
genes = genes[genes["symbol"].isin(target)]
print("target genes with coords:", len(genes))

# --- read GWAS (first 10 fields only; compute beta/se via Zhu 2016) ---
if gwas_path.endswith(".gz"):
    gw = pd.read_csv(gwas_path, sep="\t", compression="gzip", dtype={"CHR": str},
                     usecols=["CHR","BP","MarkerName","Freq1","Weight","Zscore","P-value"])
    gw = gw.rename(columns={"Weight": "N", "Zscore": "Z", "P-value": "P"})
else:
    hdr = pd.read_csv(gwas_path, sep="\t", nrows=0)
    names = [c.strip() for c in hdr.columns]
    idx = list(range(min(10, len(names))))
    gw = pd.read_csv(gwas_path, sep="\t", usecols=idx, dtype={"CHR": str})
    gw.columns = [names[i] for i in idx]
    ncol = "Effective_N" if "Effective_N" in gw.columns else "Weight"
    zcol = "Z-score" if "Z-score" in gw.columns else "Zscore"
    gw = gw.rename(columns={ncol: "N", zcol: "Z", "P-value": "P"})
    gw = gw[["CHR","BP","MarkerName","Freq1","N","Z","P"]]
gw = gw.dropna(subset=["MarkerName","CHR","BP","Z","N","Freq1"])
gw = gw[gw["MarkerName"].str.startswith("rs")]
gw["CHR"] = pd.to_numeric(gw["CHR"], errors="coerce")
gw = gw.dropna(subset=["CHR"]); gw["CHR"] = gw["CHR"].astype(int)
gw["BP"] = gw["BP"].astype(np.int64)
gw = gw.drop_duplicates(subset=["MarkerName"])
maf = gw["Freq1"].clip(0.0001, 0.9999)
denom = np.sqrt(2 * maf * (1 - maf) * (gw["N"] + gw["Z"] ** 2))
gw["beta"] = gw["Z"] / denom
gw["se"] = 1.0 / denom
gw = gw[np.isfinite(gw["beta"]) & (gw["se"] > 0)]
print("gwas snps:", len(gw), flush=True)

rows, cs_rows = [], []
for _, g in genes.iterrows():
    sub = gw[(gw["CHR"] == g["chr"]) & (gw["BP"] >= g["start"] - WIN) & (gw["BP"] <= g["end"] + WIN)]
    if len(sub) < 5:
        continue
    V = sub["se"].values ** 2
    z = sub["beta"].values / sub["se"].values
    r = W ** 2 / (W ** 2 + V)
    lbf = 0.5 * np.log1p(-r) + 0.5 * z ** 2 * r
    lbf -= lbf.max()
    pp = np.exp(lbf); pp /= pp.sum()
    order = np.argsort(-pp)
    cum = np.cumsum(pp[order])
    k = int(np.searchsorted(cum, 0.95) + 1)
    cs_idx = order[:k]
    lead = order[0]
    rows.append(dict(gene=g["symbol"], chr=g["chr"], n_snps=len(sub),
                     lead_snp=sub["MarkerName"].values[lead],
                     lead_pos=int(sub["BP"].values[lead]),
                     lead_p=float(sub["P"].values[lead]),
                     lead_pp=float(pp[lead]),
                     cs95_size=k,
                     min_p=float(sub["P"].min())))
    ss = sub.iloc[cs_idx]
    cs_rows.append(pd.DataFrame(dict(
        gene=g["symbol"], snp=ss["MarkerName"].values, pos=ss["BP"].values,
        p=ss["P"].values, pp=pp[cs_idx])))

res = pd.DataFrame(rows).sort_values("lead_p")
res.to_csv(os.path.join(outdir, f"finemap_summary_{label}.csv"), index=False)
if cs_rows:
    pd.concat(cs_rows).to_csv(os.path.join(outdir, f"credible_sets_{label}.csv"), index=False)
sig = res[res["lead_p"] < 5e-6]
print("loci with lead P<5e-6:", len(sig))
print(sig.head(20).to_string(index=False))
print("C7_DONE", label)
