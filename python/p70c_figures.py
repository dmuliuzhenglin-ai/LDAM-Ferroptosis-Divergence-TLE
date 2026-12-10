# -*- coding: utf-8 -*-
"""
p70c: sensitivity analysis (dual-annotated FerrDb genes included in BOTH pro and
anti sets) + publication-grade figures for the M2 re-analysis.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata, t as tdist, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT  = os.path.join(BASE, "results", "70_reanalysis_ferroptosis")
CACHE = os.path.join(OUT, "cache")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

gs = pd.read_pickle(os.path.join(CACHE, "genesets.pkl"))
meta_gs = pd.read_csv(os.path.join(CACHE, "geneset_meta.tsv"), sep="\t")
dual = meta_gs.loc[meta_gs["item"] == "FER_dual_driver_and_suppressor_excluded", "genes"].iloc[0].split(";")

def _walk_score(sorted_vals, hit_mask, tau, normalize=False):
    n = len(sorted_vals); nh = int(hit_mask.sum())
    if nh == 0 or nh == n:
        return np.nan
    w = np.abs(sorted_vals) ** tau
    inc = np.where(hit_mask, w / w[hit_mask].sum(), 0.0)
    dec = np.where(hit_mask, 0.0, 1.0 / (n - nh))
    walk = np.cumsum(inc - dec)
    mx, mn = walk.max(), walk.min()
    return mx if abs(mx) >= abs(mn) else mn

def gsva_like(mat, gene_sets, tau=1.0):
    n = mat.shape[1]
    ranks = np.apply_along_axis(rankdata, 1, mat)
    z = norm.ppf((ranks - 0.5) / n)
    out = {}
    for name, mask in gene_sets.items():
        sc = np.empty(n)
        for j in range(n):
            x = z[:, j]
            o = np.argsort(-x, kind="mergesort")
            sc[j] = _walk_score(x[o], mask[o], tau)
        out[name] = sc
    return pd.DataFrame(out)

def residualize(v, Z):
    Zd = np.column_stack([np.ones(len(v)), Z])
    beta, *_ = np.linalg.lstsq(Zd, v, rcond=None)
    return v - Zd @ beta

def partial_spearman(x, y, covars):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([rankdata(c) for c in covars])
    ex, ey = residualize(rx, Z), residualize(ry, Z)
    r, _ = pearsonr(ex, ey)
    df = len(x) - 2 - len(covars)
    t = r * np.sqrt(df / max(1e-12, 1 - r ** 2))
    return r, 2 * tdist.sf(abs(t), df), len(x)

def fisher_ci(r, n):
    z = np.arctanh(np.clip(r, -0.9999, 0.9999))
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return lo, hi

# ---------------- sensitivity: dual genes included in both sets ----------------
pro2 = sorted(set(gs["FER_pro"]) | set(dual))
anti2 = sorted(set(gs["FER_anti"]) | set(dual))
sens_rows = []

e134 = pd.read_pickle(os.path.join(CACHE, "GSE134697_vst.pkl"))
e638 = pd.read_pickle(os.path.join(CACHE, "GSE63808_expr_gene.pkl"))
dec638 = pd.read_pickle(os.path.join(CACHE, "GSE63808_deconv.pkl"))
dec638 = dec638.loc[e638.columns]

def masks(idx, sets):
    gi = pd.Index(idx)
    return {k: gi.isin(set(v) & set(gi)) for k, v in sets.items()}

for cname, expr, covar in [
    ("GSE134697", e134, None),
    ("GSE63808", e638, dec638["Microglia"].values),
]:
    m = masks(expr.index, {"pro2": pro2, "anti2": anti2})
    df = gsva_like(expr.values, m)
    net = df["pro2"] - df["anti2"]
    mL = pd.Index(expr.index).isin(set(gs["LDAM_full"]) & set(expr.index))
    ldam = gsva_like(expr.values, {"L": mL})["L"]
    r, p = spearmanr(ldam, net)
    sens_rows.append(dict(cohort=cname, layer="bulk", engine="gsva_like",
                          x="LDAM_full", y="FER_net_dualIncluded", r=r, p=p,
                          n=expr.shape[1], scope="marginal",
                          note="dual-annotated genes in BOTH pro and anti"))
    if covar is not None:
        r, p, n = partial_spearman(ldam.values, net.values, [covar])
        sens_rows.append(dict(cohort=cname, layer="bulk", engine="gsva_like",
                              x="LDAM_full", y="FER_net_dualIncluded", r=r, p=p, n=n,
                              scope="partial_microglia_proportion",
                              note="dual-annotated genes in BOTH pro and anti"))

# sc sensitivity
import scanpy as sc
import anndata as ad
scores_sc = pd.read_pickle(os.path.join(CACHE, "scores_sc.pkl"))
obs = pd.read_pickle(os.path.join(CACHE, "sc_obs.pkl"))
admg = ad.read_h5ad(os.path.join(BASE, "results", "58_trajectory", "microglia_dpt.h5ad"))
expr_sc = pd.DataFrame(np.asarray(admg.X).T, index=admg.var_names.str.upper().values)
expr_sc = expr_sc[~expr_sc.index.duplicated(keep="first")]
adata_sc = sc.AnnData(X=np.asarray(expr_sc.values.T), var=pd.DataFrame(index=expr_sc.index))
gi = pd.Index(expr_sc.index)
for nm, st in [("pro2", pro2), ("anti2", anti2)]:
    sc.tl.score_genes(adata_sc, gene_list=sorted(set(st) & set(gi)), score_name=nm,
                      ctrl_size=50, random_state=0)
net_sc = adata_sc.obs["pro2"].values - adata_sc.obs["anti2"].values
lnc = np.log(obs["total_counts"].values.astype(float))
lnf = np.log(obs["n_genes_by_counts"].values.astype(float))
r, p = spearmanr(scores_sc["LDAM_full"].values, net_sc)
sens_rows.append(dict(cohort="GSE190452_microglia", layer="single_cell",
                      engine="scanpy_score_genes", x="LDAM_full",
                      y="FER_net_dualIncluded", r=r, p=p, n=len(net_sc),
                      scope="marginal", note="dual-annotated genes in BOTH pro and anti"))
r, p, n = partial_spearman(scores_sc["LDAM_full"].values, net_sc, [lnc, lnf])
sens_rows.append(dict(cohort="GSE190452_microglia", layer="single_cell",
                      engine="scanpy_score_genes", x="LDAM_full",
                      y="FER_net_dualIncluded", r=r, p=p, n=n,
                      scope="partial_nCount_nFeature",
                      note="dual-annotated genes in BOTH pro and anti"))

sens = pd.DataFrame(sens_rows)
sens.to_csv(os.path.join(OUT, "sensitivity_dual_annotated.tsv"), sep="\t", index=False)
print("== sensitivity (dual included in both) ==")
print(sens.to_string(index=False))

# ---------------- figures ----------------
s134 = pd.read_pickle(os.path.join(CACHE, "scores134_gsvalike.pkl"))
s638 = pd.read_pickle(os.path.join(CACHE, "scores638_gsvalike.pkl"))
meta134 = pd.read_pickle(os.path.join(CACHE, "GSE134697_meta.pkl")).set_index("sample")

def panel_scatter(ax, x, y, xlab, ylab, title, color=None, cmap="viridis", cbar_lab=None):
    if color is None:
        ax.scatter(x, y, s=26, c="#2C5F8A", alpha=0.85, edgecolor="white", linewidth=0.4)
    else:
        sc_ = ax.scatter(x, y, s=26, c=color, cmap=cmap, alpha=0.9,
                         edgecolor="white", linewidth=0.4)
        cb = plt.colorbar(sc_, ax=ax); cb.set_label(cbar_lab, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    r, p = spearmanr(x, y)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(min(x), max(x), 50)
    ax.plot(xs, a + b * xs, color="#C0392B", lw=1.2, ls="--")
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    ax.set_title(f"{title}\nSpearman r = {r:.2f}, P = {p:.1e}, n = {len(x)}", fontsize=9)

# Fig 1: bulk before/after
fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.5))
tissue_col = (meta134.loc[e134.columns, "tissue"] == "Hippocampus").map(
    {True: "#C0392B", False: "#7BA7BC"}).values
ax = axes[0, 0]
for t, c in [("Hippocampus", "#C0392B"), ("Neocortex", "#7BA7BC")]:
    m = meta134.loc[e134.columns, "tissue"].values == t
    ax.scatter(s134["LDAM_full"].values[m], s134["FER_full"].values[m], s=26, c=c,
               label=t, alpha=0.9, edgecolor="white", linewidth=0.4)
ax.legend(fontsize=8, frameon=False)
r, p = spearmanr(s134["LDAM_full"], s134["FER_full"])
b_, a_ = np.polyfit(s134["LDAM_full"], s134["FER_full"], 1)
xs = np.linspace(s134["LDAM_full"].min(), s134["LDAM_full"].max(), 50)
ax.plot(xs, a_ + b_ * xs, color="#666666", lw=1.2, ls="--")
ax.set_xlabel("LDAM score (GSVA-like)"); ax.set_ylabel("Ferroptosis score (direction-agnostic)")
ax.set_title(f"A  GSE134697 original sets\nr = {r:.2f}, P = {p:.1e} (manuscript: 0.87)", fontsize=9)

panel_scatter(axes[0, 1], s134["LDAM_full"], s134["FER_net"],
              "LDAM score (GSVA-like)", "Net ferroptosis score (pro - anti)",
              "B  GSE134697 direction-corrected")
panel_scatter(axes[1, 0], s638["LDAM_full"], s638["FER_full"],
              "LDAM score (GSVA-like)", "Ferroptosis score (direction-agnostic)",
              "C  GSE63808 original sets",
              color=dec638["Microglia"].values, cbar_lab="Microglial proportion (NNLS)")
panel_scatter(axes[1, 1], s638["LDAM_full"], s638["FER_net"],
              "LDAM score (GSVA-like)", "Net ferroptosis score (pro - anti)",
              "D  GSE63808 direction-corrected",
              color=dec638["Microglia"].values, cbar_lab="Microglial proportion (NNLS)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_reanalysis_bulk_scatter.pdf"), dpi=300,
            bbox_inches="tight")
plt.close(fig)

# Fig 2: forest plot
bulk = pd.read_csv(os.path.join(OUT, "bulk_partial_correlations.tsv"), sep="\t")
scr = pd.read_csv(os.path.join(OUT, "sc_partial_correlations.tsv"), sep="\t")
prim = pd.concat([bulk[(bulk["engine"].isin(["gsva_like", "R_GSVA_saved"]))], scr])
labels = {
    ("original_sets", "marginal"): "original sets, marginal",
    ("overlap_removed", "marginal"): "overlap removed, marginal",
    ("LDAM_vs_pro", "marginal"): "vs pro-ferroptosis (drivers)",
    ("LDAM_vs_anti", "marginal"): "vs anti-ferroptosis (suppressors)",
    ("LDAM_vs_net", "marginal"): "vs net score (pro - anti)",
    ("original_sets", "partial_tissue"): "original, partial | tissue",
    ("original_sets", "partial_microglia_infiltration"): "original, partial | microglia infiltration",
    ("original_sets", "partial_microglia_proportion"): "original, partial | microglial proportion",
    ("overlap_removed", "partial_microglia_proportion"): "overlap removed, partial | microglial proportion",
    ("LDAM_vs_net", "partial_microglia_proportion"): "net, partial | microglial proportion",
    ("original_sets", "partial_nCount_nFeature"): "original, partial | nCount+nFeature",
    ("overlap_removed", "partial_nCount_nFeature"): "overlap removed, partial | nCount+nFeature",
    ("LDAM_vs_net", "partial_nCount_nFeature"): "net, partial | nCount+nFeature",
}

note_pretty = {
    "original_sets": "original sets",
    "overlap_removed": "overlap removed",
    "LDAM_vs_pro": "vs pro-ferroptosis (drivers)",
    "LDAM_vs_anti": "vs anti-ferroptosis (suppressors)",
    "LDAM_vs_net": "vs net score (pro - anti)",
    "original_sets_saved_R_scores": "original sets (saved R GSVA scores)",
}
scope_pretty = {
    "marginal": "marginal",
    "partial_tissue": "partial | tissue",
    "partial_microglia_infiltration": "partial | microglia infiltration",
    "partial_microglia_proportion": "partial | microglial proportion",
    "partial_nCount_nFeature": "partial | nCount+nFeature",
    "marginal_donor_level": "donor-level (n = 8)",
}
labels = {k: v for k, v in labels.items()}

cohorts = ["GSE134697", "GSE63808", "GSE190452_microglia"]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.0), sharey=False)
colors = {"marginal": "#2C5F8A", "partial": "#C0392B"}
for ax, co in zip(axes, cohorts):
    sub = prim[prim["cohort"] == co].copy()
    sub["lab"] = sub.apply(
        lambda r: f"{note_pretty.get(r['note'], r['note'])}, "
                  f"{scope_pretty.get(r['scope'], r['scope'])}", axis=1)
    sub = sub.drop_duplicates(subset=["lab"])
    sub = sub.iloc[::-1]
    ys = np.arange(len(sub))
    for i, (_, row) in enumerate(sub.iterrows()):
        lo, hi = fisher_ci(row["r"], row["n"])
        c = colors["partial" if "partial" in row["scope"] else "marginal"]
        ax.plot([lo, hi], [i, i], color=c, lw=1.4)
        ax.plot(row["r"], i, "o", color=c, ms=5)
        ax.text(hi + 0.03, i, f"{row['r']:.2f}", va="center", fontsize=7)
    ax.axvline(0, color="#999999", lw=0.8, ls=":")
    ax.set_yticks(ys); ax.set_yticklabels(sub["lab"], fontsize=7.5)
    ax.set_xlabel("Spearman r (95% CI)", fontsize=8)
    ttl = {"GSE134697": "A  GSE134697 bulk (n = 34)",
           "GSE63808": "B  GSE63808 bulk (n = 129)",
           "GSE190452_microglia": "C  GSE190452 microglia (n = 5,982 cells)"}[co]
    ax.set_title(ttl, fontsize=9)
    ax.set_xlim(-1.05, 1.25)
fig.suptitle("LDAM–ferroptosis correlation: original vs overlap-removed vs direction-corrected vs composition-adjusted",
             fontsize=10, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_reanalysis_forest.pdf"), dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 3: single-cell before/after + donor level
donor = pd.read_pickle(os.path.join(CACHE, "sc_donor.pkl"))
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
x, y = scores_sc["LDAM_full"].values, scores_sc["FER_full"].values
idx = np.random.default_rng(0).choice(len(x), 4000, replace=False)
axes[0].scatter(x[idx], y[idx], s=4, c="#2C5F8A", alpha=0.3, edgecolor="none")
r, p = spearmanr(x, y)
axes[0].set_title(f"A  Cell level, original sets\nrho = {r:.2f} (partial | nCount,nFeature: 0.37)", fontsize=9)
axes[0].set_xlabel("LDAM score (score_genes)"); axes[0].set_ylabel("Ferroptosis score")
y2 = scores_sc["FER_net"].values
axes[1].scatter(x[idx], y2[idx], s=4, c="#B03A2E", alpha=0.3, edgecolor="none")
r2, p2 = spearmanr(x, y2)
axes[1].set_title(f"B  Cell level, net score (pro - anti)\nrho = {r2:.2f}, P = {p2:.1e}", fontsize=9)
axes[1].set_xlabel("LDAM score (score_genes)"); axes[1].set_ylabel("Net ferroptosis score")
cd = donor["condition"].map({"HTLE": "#C0392B", "Control": "#7BA7BC"})
for yn, ttl, ax in [("FER_full", "original ferroptosis", axes[2])]:
    pass
axes[2].scatter(donor["LDAM_full"], donor["FER_full"], s=45, c=cd, edgecolor="black",
                linewidth=0.5, zorder=3, label=None)
r3, p3 = spearmanr(donor["LDAM_full"], donor["FER_full"])
r4, p4 = spearmanr(donor["LDAM_full"], donor["FER_net"])
for name, row in donor.iterrows():
    axes[2].scatter(row["LDAM_full"], row["FER_net"], s=45, facecolor="none",
                    edgecolor="#666666", linewidth=0.9, zorder=2)
axes[2].set_title(f"C  Donor-level means (n = 8)\noriginal r = {r3:.2f} (P = {p3:.3f}); net r = {r4:.2f} (P = {p4:.2f}, n.s.)",
                  fontsize=9)
axes[2].set_xlabel("Donor mean LDAM score")
axes[2].set_ylabel("Donor mean score\n(filled: original FER; open: net FER)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_reanalysis_sc.pdf"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures written.")
