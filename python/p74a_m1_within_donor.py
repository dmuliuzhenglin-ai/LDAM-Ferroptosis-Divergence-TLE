# -*- coding: utf-8 -*-
"""
p74a — M1: within-donor direction-resolved re-analysis (GSE190452 microglia, 8 donors).
Original (v4.0, abstract/§3.5/§5): LDAM~ferroptosis(direction-agnostic UCell module)
positive within every donor (8/8, one-sample Wilcoxon P = 0.0078); LDAM-high vs low
paired Wilcoxon P = 0.0078. Here recomputed with pro/anti/net arms.
Scores: scanpy score_genes arm scores from the 70-series re-analysis cache
(results/70_reanalysis_ferroptosis/cache/scores_sc.pkl), same scoring engine as the
original Python pipeline; cell-level n per donor is large so within-donor rho is
stable; donor-level inference via one-sample Wilcoxon on the 8 rhos and paired
Wilcoxon on per-donor high-vs-low differences.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "74_reanalysis_topreview")
C70 = os.path.join(BASE, "results", "70_reanalysis_ferroptosis", "cache")
os.makedirs(OUT, exist_ok=True)

scs = pd.read_pickle(os.path.join(C70, "scores_sc.pkl"))      # per-cell arm scores
obs = pd.read_pickle(os.path.join(C70, "sc_obs.pkl"))         # sample, condition, ...
df = pd.concat([obs.reset_index(drop=True), scs.reset_index(drop=True)], axis=1)
ARMS = ["FER_full", "FER_pro", "FER_anti", "FER_net"]

# ---------- (a) within-donor correlations ----------
per_donor = []
for d, sub in df.groupby("sample"):
    row = {"donor": d, "group": sub["condition"].iloc[0], "n_cells": len(sub)}
    for arm in ARMS:
        r, p = spearmanr(sub["LDAM_full"], sub[arm])
        row[f"rho_{arm}"] = r
    per_donor.append(row)
pd8 = pd.DataFrame(per_donor)

summary = []
for arm in ARMS:
    rhos = pd8[f"rho_{arm}"].values
    n_pos = int((rhos > 0).sum())
    sign_p = binomtest(n_pos, 8, 0.5).pvalue
    w_p = wilcoxon(rhos).pvalue if not np.allclose(rhos, 0) else np.nan
    summary.append(dict(analysis="within_donor_correlation", arm=arm,
                        n_donors_positive=n_pos, sign_test_p=sign_p,
                        median_rho=np.median(rhos),
                        wilcoxon_signed_rank_p=w_p))

# ---------- (b) paired LDAM-high vs low per donor ----------
med = df["LDAM_full"].median()
df["LDAM_level"] = np.where(df["LDAM_full"] > med, "high", "low")
paired_rows = []
for arm in ARMS:
    diffs = []
    for d, sub in df.groupby("sample"):
        hi = sub.loc[sub["LDAM_level"] == "high", arm].mean()
        lo = sub.loc[sub["LDAM_level"] == "low", arm].mean()
        diffs.append(hi - lo)
        paired_rows.append(dict(donor=d, arm=arm, mean_high=hi, mean_low=lo, diff=hi - lo))
    diffs = np.array(diffs)
    n_pos = int((diffs > 0).sum())
    sign_p = binomtest(n_pos, 8, 0.5).pvalue
    w_p = wilcoxon(diffs).pvalue if not np.allclose(diffs, 0) else np.nan
    summary.append(dict(analysis="paired_high_vs_low", arm=arm,
                        n_donors_positive=n_pos, sign_test_p=sign_p,
                        median_rho=np.nan, mean_paired_diff=diffs.mean(),
                        wilcoxon_signed_rank_p=w_p))

summ = pd.DataFrame(summary)
pd8.to_csv(os.path.join(OUT, "m1_within_donor_rhos.tsv"), sep="\t", index=False)
summ.to_csv(os.path.join(OUT, "m1_within_donor_summary.tsv"), sep="\t", index=False)
pd.DataFrame(paired_rows).to_csv(os.path.join(OUT, "m1_paired_per_donor.tsv"),
                                 sep="\t", index=False)

print("== per-donor within rhos ==")
print(pd8.round(3).to_string(index=False))
print("\n== summary ==")
print(summ.round(4).to_string(index=False))

# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
colors = {"FER_full": "#666666", "FER_pro": "#C0392B", "FER_anti": "#2C5F8A",
          "FER_net": "#7D3C98"}
labels = {"FER_full": "full (direction-agnostic)", "FER_pro": "pro (drivers)",
          "FER_anti": "anti (suppressors)", "FER_net": "net (pro - anti)"}
x = np.arange(8)
for i, arm in enumerate(ARMS):
    axes[0].scatter(x + (i - 1.5) * 0.18, pd8[f"rho_{arm}"], s=28,
                    color=colors[arm], label=labels[arm], zorder=3)
axes[0].axhline(0, color="#999999", lw=0.8, ls=":")
axes[0].set_xticks(x)
axes[0].set_xticklabels([d.replace("GSM572402", "").replace("GSM689372", "")
                         for d in pd8["donor"]], rotation=45, fontsize=7)
axes[0].set_ylabel("within-donor Spearman rho (LDAM vs arm)")
srow = summ[summ["analysis"] == "within_donor_correlation"].set_index("arm")
ann = "\n".join(f"{labels[a]}: {int(srow.loc[a,'n_donors_positive'])}/8 pos, "
                f"Wilcoxon P = {srow.loc[a,'wilcoxon_signed_rank_p']:.3g}" for a in ARMS)
axes[0].set_title("A  Within-donor LDAM correlations by arm\n" + ann, fontsize=8)
axes[0].legend(fontsize=7, frameon=False)

pr = pd.DataFrame(paired_rows)
for i, arm in enumerate(ARMS):
    sub = pr[pr["arm"] == arm].set_index("donor").loc[pd8["donor"]]
    for j, (_, r_) in enumerate(sub.iterrows()):
        axes[1].plot([i * 2 - 0.3, i * 2 + 0.3], [r_["mean_low"], r_["mean_high"]],
                     color=colors[arm], alpha=0.5, lw=1)
    axes[1].scatter(np.full(8, i * 2 - 0.3), sub["mean_low"], s=18,
                    facecolor="white", edgecolor=colors[arm], zorder=3)
    axes[1].scatter(np.full(8, i * 2 + 0.3), sub["mean_high"], s=18,
                    color=colors[arm], zorder=3)
axes[1].set_xticks([i * 2 for i in range(4)])
axes[1].set_xticklabels([labels[a] for a in ARMS], fontsize=8)
axes[1].set_ylabel("donor mean arm score (open = LDAM-low, filled = LDAM-high)")
srow2 = summ[summ["analysis"] == "paired_high_vs_low"].set_index("arm")
ann2 = "\n".join(f"{labels[a]}: {int(srow2.loc[a,'n_donors_positive'])}/8 higher in high, "
                 f"paired P = {srow2.loc[a,'wilcoxon_signed_rank_p']:.3g}" for a in ARMS)
axes[1].set_title("B  Paired LDAM-high vs low (n = 8 donors)\n" + ann2, fontsize=8)
fig.suptitle("M1: within-donor direction-resolved coupling, GSE190452 microglia", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT, "Fig_M1_within_donor_directional.pdf"), dpi=300,
            bbox_inches="tight")
print("p74a done.")
