# sc4: scDRS downstream - cell-type association, microglia heterogeneity, LDAM vs scDRS; panels A/B
import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "43_scDRS")
FIG = os.path.join(BASE, "figures", "main_figures_v2", "fig10_panels")
os.makedirs(FIG, exist_ok=True)
TRAIT = "ILAE2018_allEpilepsy"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})

ann = pd.read_csv(os.path.join(OUT, "cell_annotations.csv"), index_col=0)
score = pd.read_csv(os.path.join(OUT, f"full.{TRAIT}.score.gz"), sep="\t", index_col=0)
mg_score = pd.read_csv(os.path.join(OUT, f"microglia.{TRAIT}.score.gz"), sep="\t", index_col=0)
df = ann.join(score[["norm_score", "mc_pval", "pval"]])
assert df["norm_score"].notna().all(), "score join failed"

# ---------- 1. cell-type association (scDRS-style: in-group vs rest) ----------
rows = []
for ct in sorted(df["celltype"].unique()):
    a = df.loc[df["celltype"] == ct, "norm_score"]
    b = df.loc[df["celltype"] != ct, "norm_score"]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    # one-sided: higher in ct
    p1 = p / 2 if t > 0 else 1 - p / 2
    rows.append(dict(celltype=ct, n=len(a), mean_norm=a.mean(), mean_rest=b.mean(),
                     diff=a.mean() - b.mean(), tstat=t, pval_one=p1))
ct_df = pd.DataFrame(rows)
ct_df["fdr"] = multipletests(ct_df["pval_one"], method="fdr_bh")[1]
ct_df.to_csv(os.path.join(OUT, "downstream_celltype_association.csv"), index=False)
print(ct_df.round(4).to_string(index=False), flush=True)

# condition effect within microglia (cell-level Welch + sample-level pseudobulk)
mg = df[df["celltype"] == "Microglia"].copy()
h = mg.loc[mg["condition"] == "HTLE", "norm_score"]; c = mg.loc[mg["condition"] == "Control", "norm_score"]
t, p = stats.ttest_ind(h, c, equal_var=False)
pb = mg.groupby(["sample", "condition"])["norm_score"].mean().reset_index()
tpb, ppb = stats.ttest_ind(pb.loc[pb.condition == "HTLE", "norm_score"],
                           pb.loc[pb.condition == "Control", "norm_score"], equal_var=False)
cond_res = dict(n_htle=len(h), n_ctrl=len(c), mean_htle=h.mean(), mean_ctrl=c.mean(),
                cell_t=t, cell_p=p, pseudobulk_t=tpb, pseudobulk_p=ppb)
pd.DataFrame([cond_res]).to_csv(os.path.join(OUT, "downstream_microglia_condition.csv"), index=False)
print("microglia HTLE vs ctrl:", {k: round(v, 5) for k, v in cond_res.items()}, flush=True)

# ---------- 2. within-microglia: LDAM vs scDRS ----------
mg["scdrs"] = mg_score.loc[mg.index, "norm_score"] if mg_score.index.isin(mg.index).all() else mg["norm_score"]
# microglia scores came from microglia-only scoring run; use those (more appropriate control matching within lineage)
rho, p_rho = stats.spearmanr(mg["LDAM_score"], mg["scdrs"])
r_p, p_p = stats.pearsonr(mg["LDAM_score"], mg["scdrs"])
q75 = mg["LDAM_score"].quantile(0.75); q25 = mg["LDAM_score"].quantile(0.25)
hi = mg.loc[mg["LDAM_score"] >= q75, "scdrs"]; lo = mg.loc[mg["LDAM_score"] <= q25, "scdrs"]
t_hl, p_hl = stats.ttest_ind(hi, lo, equal_var=False)
u_hl, p_mw = stats.mannwhitneyu(hi, lo, alternative="greater")
med = mg["LDAM_score"].median()
hi2 = mg.loc[mg["LDAM_score"] >= med, "scdrs"]; lo2 = mg.loc[mg["LDAM_score"] < med, "scdrs"]
t_m, p_m = stats.ttest_ind(hi2, lo2, equal_var=False)
# FDR across the 4 within-microglia tests
pvals = [p_rho, p_hl, p_mw, p_m]
fdrs = multipletests(pvals, method="fdr_bh")[1]
het = pd.DataFrame([
    dict(test="Spearman LDAM vs scDRS", stat=rho, pval=p_rho, fdr=fdrs[0]),
    dict(test="Pearson LDAM vs scDRS", stat=r_p, pval=p_p, fdr=np.nan),
    dict(test="LDAM-Q4 vs Q1 t-test", stat=t_hl, pval=p_hl, fdr=fdrs[1]),
    dict(test="LDAM-Q4 vs Q1 MannWhitney(greater)", stat=u_hl, pval=p_mw, fdr=fdrs[2]),
    dict(test="LDAM-high vs low (median) t-test", stat=t_m, pval=p_m, fdr=fdrs[3]),
])
het.to_csv(os.path.join(OUT, "downstream_LDAM_vs_scDRS.csv"), index=False)
print(het.to_string(index=False), flush=True)

# also ferroptosis correlation (secondary)
rho_f, p_f = stats.spearmanr(mg["Ferroptosis_score"], mg["scdrs"])
print(f"Ferroptosis vs scDRS: rho={rho_f:.4f} p={p_f:.3e}", flush=True)

# ---------- panel A: UMAP colored by scDRS norm score + violin by cell type ----------
adata = sc.read_h5ad(os.path.join(OUT, "gse190452_annotated.h5ad"))
adata.obs = adata.obs.join(df[["norm_score"]])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
u = adata.obsm["X_umap"]
v = adata.obs["norm_score"].values
order = np.argsort(v)
vmax = np.percentile(np.abs(v), 99)
sc_plot = ax.scatter(u[order, 0], u[order, 1], c=v[order], s=0.3, cmap="RdBu_r",
                     vmin=-vmax, vmax=vmax, rasterized=True)
ax.set_xticks([]); ax.set_yticks([])
for s in ["top", "right", "left", "bottom"]:
    ax.spines[s].set_visible(False)
ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
ax.set_title("scDRS disease score (ILAE 2018 all-epilepsy GWAS)", fontsize=10)
cb = fig.colorbar(sc_plot, ax=ax, fraction=0.04, pad=0.01)
cb.set_label("normalized score", fontsize=8)
cb.ax.tick_params(labelsize=7)

ax = axes[1]
cts = ct_df.sort_values("mean_norm", ascending=False)["celltype"].tolist()
data = [df.loc[df["celltype"] == ct, "norm_score"].values for ct in cts]
colors = ["#d62728" if f < 0.05 and d > 0 else "#1f77b4" if f < 0.05 else "#999999"
          for f, d in zip(ct_df.set_index("celltype").loc[cts, "fdr"], ct_df.set_index("celltype").loc[cts, "diff"])]
vp = ax.violinplot(data, showmedians=True, widths=0.85)
for body, col in zip(vp["bodies"], colors):
    body.set_facecolor(col); body.set_alpha(0.8)
vp["cmedians"].set_color("black"); vp["cbars"].set_color("grey"); vp["cmins"].set_color("grey"); vp["cmaxes"].set_color("grey")
ax.set_xticks(range(1, len(cts) + 1)); ax.set_xticklabels(cts, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("scDRS normalized score")
ax.axhline(0, color="lightgrey", lw=0.8, ls="--")
ax.set_title("Cell-type association (red = FDR<0.05 higher)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "panel_A.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- panel B: LDAM vs scDRS within microglia ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
cond_col = mg["condition"].map({"HTLE": "#d62728", "Control": "#1f77b4"})
ax.scatter(mg["LDAM_score"], mg["scdrs"], s=3, c=cond_col, alpha=0.45, rasterized=True)
z = np.polyfit(mg["LDAM_score"], mg["scdrs"], 1)
xs = np.linspace(mg["LDAM_score"].min(), mg["LDAM_score"].max(), 100)
ax.plot(xs, np.polyval(z, xs), color="black", lw=1.5)
ax.set_xlabel("LDAM signature score (353 genes)")
ax.set_ylabel("scDRS normalized disease score")
ax.set_title(f"Microglia: Spearman rho = {rho:.3f}, P = {p_rho:.2e} (FDR = {fdrs[0]:.2e})", fontsize=10)
import matplotlib.patches as mpatches
ax.legend(handles=[mpatches.Patch(color="#d62728", label="HTLE"), mpatches.Patch(color="#1f77b4", label="Control")],
          frameon=False, fontsize=8)

ax = axes[1]
grp = pd.DataFrame({"score": pd.concat([hi, lo]),
                    "group": ["LDAM-high (Q4)"] * len(hi) + ["LDAM-low (Q1)"] * len(lo)})
bp = ax.violinplot([lo.values, hi.values], showmedians=True, widths=0.7)
for body, col in zip(bp["bodies"], ["#1f77b4", "#d62728"]):
    body.set_facecolor(col); body.set_alpha(0.8)
bp["cmedians"].set_color("black"); bp["cbars"].set_color("grey"); bp["cmins"].set_color("grey"); bp["cmaxes"].set_color("grey")
# jitter points
rng = np.random.default_rng(0)
for i, vals in enumerate([lo.values, hi.values]):
    sub = rng.choice(vals, size=min(500, len(vals)), replace=False)
    ax.scatter(rng.normal(i + 1, 0.04, len(sub)), sub, s=2, color="black", alpha=0.3, rasterized=True)
ax.set_xticks([1, 2]); ax.set_xticklabels([f"LDAM-low Q1\nn={len(lo)}", f"LDAM-high Q4\nn={len(hi)}"], fontsize=9)
ax.set_ylabel("scDRS normalized disease score")
ax.set_title(f"Q4 vs Q1: t = {t_hl:.2f}, P = {p_hl:.2e} (FDR = {fdrs[1]:.2e})", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "panel_B.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("panels saved", flush=True)

# ---------- summary.txt ----------
with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("scDRS analysis summary (results/43_scDRS)\n")
    f.write("=" * 60 + "\n")
    f.write("GWAS: ILAE Consortium 2018 all-epilepsy (GCST007343; 15,212 cases / 29,677 controls)\n")
    f.write("Gene scores: results/41_MAGMA/all_genes_results.csv.gz (24,841 genes) - validated MAGMA-model\n")
    f.write("  re-implementation. .gs file: top-1000 genes by Z, weight=zscore (replicates `scdrs munge-gs`).\n")
    f.write(f"snRNA: GSE190452, 63,825 QC-passed nuclei (4 HTLE / 4 control hippocampi), 8 cell types;\n")
    f.write(f"  5,982 microglia nuclei. De novo scanpy annotation (Seurat RDS unreadable in Python; documented).\n")
    f.write(f"scDRS: preprocess (covariates total_counts, n_genes, pct_mito) + score_cell, n_ctrl=1000,\n")
    f.write(f"  weight_opt=vs, 793/1000 gene-set genes matched in snRNA data.\n\n")
    f.write("Cell-type association (one-sided Welch t vs all other cells, BH-FDR):\n")
    f.write(ct_df.round(5).to_string(index=False) + "\n\n")
    f.write(f"Microglia HTLE vs Control norm_score: cell-level Welch t={t:.3f} P={p:.3e};\n")
    f.write(f"  sample pseudobulk t={tpb:.3f} P={ppb:.3e} (means: HTLE {h.mean():.4f}, Ctrl {c.mean():.4f})\n\n")
    f.write("Within-microglia LDAM vs scDRS:\n")
    f.write(het.to_string(index=False) + "\n")
    f.write(f"Ferroptosis score vs scDRS: Spearman rho={rho_f:.4f} P={p_f:.3e}\n")
print("summary written", flush=True)
