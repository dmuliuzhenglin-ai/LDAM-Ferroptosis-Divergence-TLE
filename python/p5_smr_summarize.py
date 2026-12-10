# -*- coding: utf-8 -*-
"""Summarize SMR+HEIDI results (results/45_SMR_HEIDI) and draw panel_SMR.png."""
import os, math
import pandas as pd
import numpy as np

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "45_SMR_HEIDI")
FIG = os.path.join(BASE, "figures", "main_figures_v2", "fig10_panels")
os.makedirs(FIG, exist_ok=True)

GENES = ["LPCAT2", "S100A10", "CD9", "SYNGR2", "LGALS3"]
TISSUES = ["cortex", "hippocampus"]

rows = []
for g in GENES:
    for t in TISSUES:
        f_def = os.path.join(OUT, f"smr_{g}_{t}.smr")
        f_rel = os.path.join(OUT, f"smr_{g}_{t}_relaxed.smr")
        used, mode = None, None
        if os.path.exists(f_def) and sum(1 for _ in open(f_def)) > 1:
            used, mode = f_def, "default (peqtl-smr 5e-8)"
        elif os.path.exists(f_rel) and sum(1 for _ in open(f_rel)) > 1:
            used, mode = f_rel, "RELAXED (peqtl-smr 1; top eQTL below 5e-8)"
        if used is None:
            rows.append(dict(gene=g, tissue=t, mode="no probe available"))
            continue
        d = pd.read_csv(used, sep="\t").iloc[0]
        rows.append(dict(
            gene=g, tissue=t, mode=mode,
            topSNP=d["topSNP"], p_eQTL=d["p_eQTL"],
            b_SMR=d["b_SMR"], se_SMR=d["se_SMR"], p_SMR=d["p_SMR"],
            OR=math.exp(d["b_SMR"]),
            OR_lo=math.exp(d["b_SMR"] - 1.96 * d["se_SMR"]),
            OR_hi=math.exp(d["b_SMR"] + 1.96 * d["se_SMR"]),
            p_HEIDI=d["p_HEIDI"], nsnp_HEIDI=d["nsnp_HEIDI"],
        ))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "smr_heidi_results.csv"), index=False)

L = []
L.append("SMR + HEIDI test: LPCAT2 / S100A10 / CD9 / SYNGR2 / LGALS3")
L.append("exposure = MetaBrain brain eQTL (cortex-EUR N=2681, hippocampus-EUR N=168);")
L.append("outcome = ILAE 2018 all-epilepsy GWAS (GCST007343; 15,212 cases / 29,677 controls)")
L.append("=" * 78)
L.append("")
L.append("METHODS")
L.append("  SMR v1.3.1 (Windows binary smr-1.3.1-win.exe). Inputs prepared by")
L.append("  scripts/p4_smr_prep.py: per gene x tissue eQTL summary files (SMR query")
L.append("  format) from the harmonized cis tables of results/42_MR_coloc, converted to")
L.append("  BESD (besd_<gene>_<tissue>.{besd,epi,esi}); outcome ILAE_all_epilepsy.ma")
L.append("  (14,688 SNPs; beta/se derived from METAL Zscore+Weight: se=1/sqrt(2f(1-f)(N+z^2)),")
L.append("  beta=z*se, per-SNP effective N; identical derivation to the MR pipeline).")
L.append("  LD reference: g1000_smr_region.{bed,bim,fam} = 1000G EUR (g1000_eur) genotypes")
L.append("  subset to the union of analysis SNPs (LD is computed only among analysis SNPs,")
L.append("  so estimates are identical to using the full panel).")
L.append("  Command: smr --bfile g1000_smr_region --gwas-summary ILAE_all_epilepsy.ma")
L.append("    --beqtl-summary besd_<g>_<t> --out smr_<g>_<t> --thread-num 4")
L.append("    --diff-freq-prop 0.9  [default SMR + HEIDI thresholds; HEIDI pass = P>0.01]")
L.append("  --diff-freq-prop 0.9 keeps SNPs whose MetaBrain EUR allele frequency differs")
L.append("  from the 1000G panel (MetaBrain frequency definition differs from 1000G;")
L.append("  diagnosed in scripts/p4c_diagnose_freq.py); alleles themselves match.")
L.append("  SYNGR2 hippocampus: gene not present in MetaBrain hippocampus release (n/a).")
L.append("")
L.append("RESULTS (outcome: all epilepsy)")
hdr = f"{'gene':<8}{'tissue':<12}{'topSNP':<13}{'b_SMR':>9}{'se':>9}{'OR(95%CI)':>22}{'P_SMR':>11}{'P_HEIDI':>10}{'nSNP':>6}  note"
L.append(hdr)
L.append("-" * 110)
for _, r in df.iterrows():
    if "b_SMR" not in r or pd.isna(r.get("b_SMR")):
        L.append(f"{r['gene']:<8}{r['tissue']:<12}{'-':<13}{'-':>9}{'-':>9}{'-':>22}{'-':>11}{'-':>10}{'-':>6}  {r['mode']}")
        continue
    heidi = "NA" if pd.isna(r["p_HEIDI"]) else f"{r['p_HEIDI']:.3g}"
    nsnp = "-" if pd.isna(r["nsnp_HEIDI"]) else str(int(r["nsnp_HEIDI"]))
    note = "RELAXED probe selection" if r["mode"].startswith("RELAXED") else ""
    if heidi == "NA":
        note = (note + "; " if note else "") + "HEIDI n/a (<3 eligible SNPs)"
    orstr = f"{r['OR']:.3f} ({r['OR_lo']:.3f}-{r['OR_hi']:.3f})"
    L.append(f"{r['gene']:<8}{r['tissue']:<12}{r['topSNP']:<13}{r['b_SMR']:>9.4f}{r['se_SMR']:>9.4f}"
             f"{orstr:>22}{r['p_SMR']:>11.3g}{heidi:>10}{nsnp:>6}  {note}")
L.append("")
L.append("Default probe-selection threshold (top cis-eQTL P<5e-8) was met only by the")
L.append("four cortex probes (LPCAT2 topP=2.5e-85, S100A10 7.5e-42, CD9 2.0e-12,")
L.append("LGALS3 1.1e-19). SYNGR2 cortex (topP=1.4e-7) and all hippocampus probes")
L.append("(topP 4.7e-5 to 8.8e-3) were run with --peqtl-smr 1 and are exploratory.")
L.append("")
L.append("CONCORDANCE WITH IVW MR / COLOC (results/42_MR_coloc/summary.txt)")
L.append("  * SMR: no gene x tissue reaches P_SMR<0.05 (range 0.176-0.930) - fully")
L.append("    consistent with IVW MR, where LPCAT2/S100A10/CD9/SYNGR2 were all null.")
L.append("  * LGALS3 cortex: the only nominal IVW signal (OR=0.948, P=0.034) is NOT")
L.append("    replicated by SMR (b=-0.040, OR=0.961, P_SMR=0.176, P_HEIDI=0.214, 15 SNPs).")
L.append("    Direction agrees (protective), but SMR - which down-weights non-colocalized")
L.append("    signal - is null, matching coloc PP.H4=0.0088 (PP.H1 dominates).")
L.append("  * HEIDI: where computable, P_HEIDI>0.01 for all probes except LPCAT2 cortex")
L.append("    (P_HEIDI=0.0345, pass) - but its SMR test itself is null (P=0.815), so no")
L.append("    gene shows both a significant SMR effect and a passing HEIDI test.")
L.append("  * Conclusion: SMR+HEIDI corroborates the MR/coloc verdict - no support for")
L.append("    single-gene genetic causality of these 5 hubs in epilepsy; genetic-level")
L.append("    evidence remains the MAGMA gene-set enrichment (results/41_MAGMA).")
L.append("")
L.append("NOTE: a legacy LGALS3-only run exists in SMR_analysis/ (HS_gwas.ma with a")
L.append("  constant N=30480; b_SMR=-0.011, P_SMR=0.068, P_HEIDI=0.509). The present run")
L.append("  supersedes it: per-SNP effective N from METAL Weight and the same beta/se")
L.append("  derivation as the rest of the pipeline.")
L.append("")
L.append("FILES: eqtl_<g>_<t>.txt, besd_<g>_<t>.*, ILAE_all_epilepsy.ma, smr_<g>_<t>.smr")
L.append("  (+ _relaxed variants), smr_heidi_results.csv, g1000_smr_region.{bed,bim,fam}")
L.append("Scripts: scripts/p4_smr_prep.py, p4b_subset_ldref.py, p4c_diagnose_freq.py,")
L.append("  p5_smr_summarize.py")

txt = "\n".join(L)
with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
    f.write(txt + "\n")
print(txt[:1200])
print("...")

# ---- plot ----
from daimon_runtime import setup_plot
setup_plot()
import matplotlib.pyplot as plt

d = df.dropna(subset=["b_SMR"]).copy()
d["neglog10"] = -np.log10(d["p_SMR"])
d["label"] = d["gene"] + "\n" + d["tissue"].str[:5]
colors = ["#2166ac" if t == "cortex" else "#b2182b" for t in d["tissue"]]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(d))
ax.bar(x, d["neglog10"], color=colors, width=0.65, edgecolor="black", linewidth=0.6)
ax.axhline(-math.log10(0.05), ls="--", lw=1, color="grey")
ax.text(len(d) - 0.4, -math.log10(0.05) + 0.03, "P = 0.05", fontsize=8, color="grey", ha="right")
for xi, (_, r) in zip(x, d.iterrows()):
    heidi = "HEIDI n/a" if pd.isna(r["p_HEIDI"]) else f"P$_{{HEIDI}}$={r['p_HEIDI']:.2g}"
    ax.text(xi, r["neglog10"] + 0.03, heidi, ha="center", fontsize=7.5, rotation=0)
ax.set_xticks(x)
ax.set_xticklabels(d["label"], fontsize=8)
ax.set_ylabel(r"SMR  $-\log_{10}(P)$")
ax.set_title("SMR + HEIDI: MetaBrain brain eQTL → ILAE 2018 all epilepsy", fontsize=10)
ax.set_ylim(0, max(d["neglog10"]) * 1.35 + 0.15)
import matplotlib.patches as mpatches
ax.legend(handles=[mpatches.Patch(color="#2166ac", label="cortex (N=2681)"),
                   mpatches.Patch(color="#b2182b", label="hippocampus (N=168)")],
          frameon=False, fontsize=8, loc="upper right")
fp = os.path.join(FIG, "panel_SMR.png")
fig.savefig(fp, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", fp)
