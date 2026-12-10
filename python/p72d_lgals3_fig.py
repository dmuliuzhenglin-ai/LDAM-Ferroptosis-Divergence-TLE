# -*- coding: utf-8 -*-
"""p72d: LGALS3 figure for the direction-corrected re-analysis."""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "72_reanalysis_legacy")
C70 = os.path.join(BASE, "results", "70_reanalysis_ferroptosis", "cache")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

e134 = pd.read_pickle(os.path.join(C70, "GSE134697_vst.pkl"))
meta = pd.read_pickle(os.path.join(C70, "GSE134697_meta.pkl")).set_index("sample")
s134 = pd.read_pickle(os.path.join(C70, "scores134_gsvalike.pkl"))
mask = (meta.loc[e134.columns, "tissue"] == "Hippocampus").values
lg = e134.loc["LGALS3"].values[mask]

res = pd.read_csv(os.path.join(OUT, "lgals3_directional_correlations.tsv"), sep="\t")

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
for ax, ycol, ttl in [(axes[0], "FER_full", "A  LGALS3 vs ferroptosis (direction-agnostic)"),
                      (axes[1], "FER_net", "B  LGALS3 vs net ferroptosis (pro - anti)")]:
    y = s134[ycol].values[mask]
    r, p = spearmanr(lg, y)
    ax.scatter(y, lg, s=30, c="#2C5F8A", alpha=0.85, edgecolor="white", linewidth=0.4)
    b, a = np.polyfit(y, lg, 1)
    xs = np.linspace(y.min(), y.max(), 50)
    ax.plot(xs, a + b * xs, color="#C0392B", ls="--", lw=1.2)
    ax.set_xlabel(f"{ycol} score (GSVA-like)"); ax.set_ylabel("LGALS3 expression (vst)")
    ax.set_title(f"{ttl}\nTLE hippocampus n = 17: rho = {r:.2f}, P = {p:.3f}", fontsize=9)

# panel C: partial | LDAM, bulk hippocampus vs sc pseudobulk
sub_b = res[(res["cohort"] == "GSE134697") & (res["sample_subset"] == "hippocampus_only") &
            (res["scope"] == "partial|LDAM")]
sub_s = res[(res["layer"] == "donor_pseudobulk") & (res["scope"] == "partial|LDAM")]
order = ["FER_full", "FER_pro", "FER_anti", "FER_net"]
labels = ["full", "pro", "anti", "net"]
xpos = np.arange(4)
bv = sub_b.set_index("y").loc[order, "r"].values
bp = sub_b.set_index("y").loc[order, "p"].values
sv = sub_s.set_index("y").loc[order, "r"].values
sp = sub_s.set_index("y").loc[order, "p"].values
w = 0.36
bars1 = axes[2].bar(xpos - w/2, bv, w, color="#2C5F8A", label="bulk GSE134697 hippo (n=17)")
bars2 = axes[2].bar(xpos + w/2, sv, w, color="#C0392B",
                    label="sc GSE190452 pseudobulk (n=8)")
for x, v, p in zip(xpos - w/2, bv, bp):
    axes[2].text(x, v + 0.04 * np.sign(v + 1e-9), f"{v:.2f}\nP={p:.2f}",
                 ha="center", fontsize=7)
for x, v, p in zip(xpos + w/2, sv, sp):
    axes[2].text(x, v + 0.04 * np.sign(v + 1e-9), f"{v:.2f}\nP={p:.2f}",
                 ha="center", fontsize=7)
axes[2].axhline(0, color="#999999", lw=0.8)
axes[2].set_xticks(xpos); axes[2].set_xticklabels(labels, fontsize=8)
axes[2].set_ylabel("partial Spearman r (LGALS3 ~ score | LDAM)")
axes[2].set_ylim(-0.6, 1.05)
axes[2].set_title("C  LGALS3 partial correlation given LDAM\n(manuscript claim: partial r = 0.82, P = 0.024 on ferroptosis side)",
                  fontsize=9)
axes[2].legend(fontsize=7.5, frameon=False)
fig.suptitle("LGALS3 axis under direction-corrected ferroptosis scoring", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(OUT, "Fig_lgals3_directional.pdf"), dpi=300, bbox_inches="tight")
print("p72d done.")
