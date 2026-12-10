# sc6: liana differential (HTLE vs Control), LGALS3 focus, panels C/D, summaries
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "48_liana")
FIG = os.path.join(BASE, "figures", "main_figures_v2", "fig10_panels")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})

KEY = ["source", "target", "ligand_complex", "receptor_complex"]
ht = pd.read_csv(os.path.join(OUT, "liana_rank_aggregate_custom_HTLE.csv"))
ct = pd.read_csv(os.path.join(OUT, "liana_rank_aggregate_custom_Control.csv"))
ht["LR"] = ht["ligand_complex"] + "->" + ht["receptor_complex"]
ct["LR"] = ct["ligand_complex"] + "->" + ct["receptor_complex"]

m = ht.merge(ct, on=KEY + ["LR"], how="outer", suffixes=("_HTLE", "_Control"))
for c in ["magnitude_rank", "specificity_rank", "lr_means"]:
    m[c + "_HTLE"] = m[c + "_HTLE"].fillna(1.0 if "rank" in c else 0.0)
    m[c + "_Control"] = m[c + "_Control"].fillna(1.0 if "rank" in c else 0.0)
m["delta_mag"] = m["magnitude_rank_Control"] - m["magnitude_rank_HTLE"]  # >0 = stronger in HTLE
m["score_HTLE"] = -np.log10(m["magnitude_rank_HTLE"].clip(1e-300))
m["score_Control"] = -np.log10(m["magnitude_rank_Control"].clip(1e-300))
m.to_csv(os.path.join(OUT, "liana_merged_HTLE_vs_Control.csv"), index=False)

# ---------- microglia-sender differential ----------
mg = m[m["source"] == "Microglia"].copy()
mg["pair"] = mg["source"] + "->" + mg["target"]
mg = mg.sort_values("delta_mag", ascending=False)
mg.to_csv(os.path.join(OUT, "liana_microglia_sender_differential.csv"), index=False)
top_up = mg.head(12); top_dn = mg.tail(12).sort_values("delta_mag")
top = pd.concat([top_up, top_dn]).drop_duplicates(subset=["LR", "target"])
print("top HTLE-up:\n", top_up[["LR", "target", "magnitude_rank_HTLE", "magnitude_rank_Control"]].head(8).to_string(index=False), flush=True)

# ---------- LGALS3 focus ----------
lg = m[m["ligand_complex"].str.contains("LGALS3", na=False)].copy()
lg.to_csv(os.path.join(OUT, "liana_LGALS3_interactions.csv"), index=False)
receptors = ["PTPRC", "ITGB2", "TREM2", "MERTK", "CD44"]
lg_foc = lg[lg["receptor_complex"].isin(receptors)]
print("LGALS3 rows:", len(lg), "; focused-receptor rows:", len(lg_foc), flush=True)
print(lg_foc[["source", "target", "receptor_complex", "magnitude_rank_HTLE", "magnitude_rank_Control",
              "lr_means_HTLE", "lr_means_Control"]].to_string(index=False), flush=True)
# microglia-sender LGALS3
lg_mg = lg_foc[lg_foc["source"] == "Microglia"]

# ---------- ferroptosis-related ----------
ferr = set(g.strip() for g in open(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"), encoding="utf-8") if g.strip())
m["ferr_hit"] = m["ligand_complex"].isin(ferr) | m["receptor_complex"].isin(ferr)
ferr_mg = m[m["ferr_hit"] & (m["source"] == "Microglia")].sort_values("delta_mag", ascending=False)
ferr_mg.to_csv(os.path.join(OUT, "liana_ferroptosis_related_microglia.csv"), index=False)
print("ferroptosis-related microglia-sender rows:", len(ferr_mg), flush=True)

# ---------- panel C: dotplot top differential (microglia sender), split by condition ----------
sel = top.copy()
sel["ylabel"] = sel["LR"]
sel["xlabel"] = sel["target"]
ylabels = sel.groupby("ylabel")["delta_mag"].mean().abs().sort_values(ascending=False).index.tolist()[:16]
sel = sel[sel["ylabel"].isin(ylabels)]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, cond in zip(axes, ["HTLE", "Control"]):
    xcats = sorted(sel["xlabel"].unique())
    for _, r in sel.iterrows():
        x = xcats.index(r["xlabel"]); y = ylabels.index(r["ylabel"])
        size = -np.log10(max(r[f"specificity_rank_{cond}"], 1e-6)) * 30
        color = r[f"lr_means_{cond}"]
        ax.scatter(x, y, s=size, c=[color], cmap="Reds", vmin=0,
                   vmax=sel["lr_means_HTLE"].max(), edgecolor="grey", linewidth=0.4)
    ax.set_xticks(range(len(xcats))); ax.set_xticklabels(xcats, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_title(f"{cond} (sender: Microglia)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel("ligand -> receptor")
# size legend
for s, lab in [(30, "p=1"), (60, "1e-2"), (90, "1e-3")]:
    axes[1].scatter([], [], s=s, c="white", edgecolor="grey", label=f"spec {lab}")
axes[1].legend(scatterpoints=1, frameon=False, fontsize=7, loc="upper right", title="specificity", title_fontsize=8)
fig.suptitle("Top differential LR pairs (microglia sender): dot size = specificity, color = expression magnitude", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "panel_C.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- panel D: LGALS3 heatmap across receivers, HTLE vs Control ----------
if len(lg_mg) == 0:
    lg_mg = lg_foc  # fallback: any sender
piv_h = lg_mg.pivot_table(index="receptor_complex", columns="target", values="score_HTLE", aggfunc="max").fillna(0)
piv_c = lg_mg.pivot_table(index="receptor_complex", columns="target", values="score_Control", aggfunc="max").fillna(0)
all_cols = sorted(set(piv_h.columns) | set(piv_c.columns))
all_rows = sorted(set(piv_h.index) | set(piv_c.index))
piv_h = piv_h.reindex(index=all_rows, columns=all_cols, fill_value=0)
piv_c = piv_c.reindex(index=all_rows, columns=all_cols, fill_value=0)
fig, axes = plt.subplots(1, 2, figsize=(11, 2.2 + 0.42 * len(all_rows)), sharey=True)
vmax = max(piv_h.values.max(), piv_c.values.max())
for ax, piv, name in zip(axes, [piv_c, piv_h], ["Control", "HTLE"]):
    im = ax.imshow(piv.values, cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=9)
    ax.set_title(f"{name}: LGALS3 ligand (microglia sender)", fontsize=10)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if piv.values[i, j] > 0.6 * vmax else "black")
fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="-log10(magnitude rank)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "panel_D.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("panels C/D saved", flush=True)

# ---------- summary.txt + README ----------
with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("liana cell-cell communication summary (results/48_liana)\n")
    f.write("=" * 60 + "\n")
    f.write("Data: GSE190452 snRNA, full object 63,825 nuclei, 8 annotated cell types, split by condition\n")
    f.write("Method: liana 1.10.0 rank_aggregate (CellPhoneDB, Connectome, log2FC, NATMI, SingleCellSignalR\n")
    f.write("  consensus), expr_prop=0.1, min_cells=10, n_perms=100, per condition.\n")
    f.write("Resource: liana 'consensus' (4,620 pairs) + 7 custom LGALS3 glycan-binding receptor pairs\n")
    f.write("  (PTPRC, ITGB2, TREM2, MERTK, CD44, ITGAM, LAG3) from prior CellChat annotation (results/22_*).\n")
    f.write(f"Interactions: HTLE {len(ht)}, Control {len(ct)}, merged {len(m)}\n")
    f.write(f"Microglia-sender pairs: {len(mg)}; ferroptosis-related microglia-sender: {len(ferr_mg)}\n\n")
    f.write("Top-5 HTLE-strengthened microglia-sender LR pairs (by delta magnitude rank):\n")
    f.write(top_up[["LR", "target", "magnitude_rank_HTLE", "magnitude_rank_Control"]].head(5).to_string(index=False) + "\n\n")
    f.write("LGALS3-as-ligand interactions (focused receptors PTPRC/ITGB2/TREM2/MERTK/CD44):\n")
    f.write(lg_foc[["source", "target", "receptor_complex", "magnitude_rank_HTLE", "magnitude_rank_Control"]].to_string(index=False) + "\n")
print("summary written", flush=True)
