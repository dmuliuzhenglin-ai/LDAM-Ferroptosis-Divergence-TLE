# -*- coding: utf-8 -*-
"""Prep for SMR+HEIDI (results/45_SMR_HEIDI).
Builds:
  1) ILAE_all_epilepsy.ma (SMR .ma format) from data/gwas/ILAE2018_all_epilepsy_METAL.gz,
     restricted to the union of SNPs in the harmonized cis-region tables (same beta/se
     derivation as the MR pipeline: se=1/sqrt(2*f*(1-f)*(N+z^2)), beta=z*se w.r.t. Allele1).
  2) Per gene x tissue exposure files in SMR plain-text query format
     (SNP Chr BP A1 A2 Freq Probe Probe_Chr Probe_bp Gene Orientation b se p)
     from results/42_MR_coloc/harmonized_*_vs_ILAEall.csv (exposure columns).
"""
import os, gzip
import pandas as pd
from scipy.stats import chi2

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
RES42 = os.path.join(BASE, "results", "42_MR_coloc")
OUT = os.path.join(BASE, "results", "45_SMR_HEIDI")
os.makedirs(OUT, exist_ok=True)

GENES = ["LPCAT2", "S100A10", "CD9", "SYNGR2", "LGALS3"]
TISSUES = ["cortex", "hippocampus"]

# gene chr / TSS / strand from MetaBrain raw tsvs (header row fields GeneChr/GenePos/GeneStrand)
meta = {}
for g in GENES:
    for t in TISSUES:
        p = os.path.join(RES42, f"exposure_{g}_MetaBrain_{t}_raw.tsv")
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            df = pd.read_csv(p, sep="\t", nrows=1)
            meta[g] = dict(chr=int(df["GeneChr"][0]), pos=int(df["GenePos"][0]),
                           strand=df["GeneStrand"][0])
            break
if "LGALS3" not in meta:
    meta["LGALS3"] = dict(chr=14, pos=55124110, strand="+")  # as in existing LGALS3_cortex_eqtl.txt
print("gene meta:", meta)

all_snps = set()
n_exp = {}
for g in GENES:
    for t in TISSUES:
        h = os.path.join(RES42, f"harmonized_{g}_{t}_vs_ILAEall.csv")
        if not os.path.exists(h):
            print("MISSING harmonized:", h); continue
        d = pd.read_csv(h)
        m = meta[g]
        ea = d["EA"].str.upper()
        a1 = d["A1"].str.upper(); a2 = d["A2"].str.upper()
        other = [x if e == y else y for e, x, y in zip(ea, a2, a1)]  # allele != EA
        exp = pd.DataFrame(dict(
            SNP=d["SNP"], Chr=d["chr"].astype(int), BP=d["pos"].astype(int),
            A1=ea, A2=other, Freq=d["eaf"],
            Probe=g, Probe_Chr=m["chr"], Probe_bp=m["pos"], Gene=g,
            Orientation=m["strand"], b=d["beta"], se=d["se"], p=d["p"]))
        exp = exp.dropna(subset=["b", "se", "p"])
        exp = exp[exp["se"] > 0]
        fp = os.path.join(OUT, f"eqtl_{g}_{t}.txt")
        exp.to_csv(fp, sep="\t", index=False, float_format="%.6g")
        n_exp[f"{g}_{t}"] = len(exp)
        all_snps.update(exp["SNP"])
        print(f"{g} {t}: {len(exp)} SNPs -> {fp}")

print("union SNPs for .ma:", len(all_snps))

# ---- build .ma restricted to union SNPs ----
rows = []
with gzip.open(os.path.join(BASE, "data", "gwas", "ILAE2018_all_epilepsy_METAL.gz"), "rt") as f:
    header = f.readline().rstrip("\n").split("\t")
    iM = header.index("MarkerName"); iA1 = header.index("Allele1"); iA2 = header.index("Allele2")
    iF = header.index("Freq1"); iW = header.index("Weight"); iZ = header.index("Zscore")
    for line in f:
        p = line.rstrip("\n").split("\t")
        if p[iM] in all_snps:
            try:
                fr = float(p[iF]); w = float(p[iW]); z = float(p[iZ])
            except ValueError:
                continue
            rows.append((p[iM], p[iA1].upper(), p[iA2].upper(), fr, w, z))

g = pd.DataFrame(rows, columns=["SNP", "A1", "A2", "freq", "N", "z"])
g["se"] = 1.0 / (2 * g["freq"] * (1 - g["freq"]) * (g["N"] + g["z"] ** 2)) ** 0.5
g["b"] = g["z"] * g["se"]
g["p"] = chi2.sf(g["z"] ** 2, 1)
ma = g[["SNP", "A1", "A2", "freq", "b", "se", "p", "N"]]
ma = ma[(ma["freq"] > 0) & (ma["freq"] < 1)]
fp = os.path.join(OUT, "ILAE_all_epilepsy.ma")
ma.to_csv(fp, sep="\t", index=False, float_format="%.6g")
print(".ma SNPs:", len(ma), "->", fp)
missing = all_snps - set(ma["SNP"])
print("exposure SNPs not in GWAS .ma:", len(missing))
