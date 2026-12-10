# -*- coding: utf-8 -*-
"""
p72c: mouse kainate model (GSE88992) re-analysis with direction-corrected
ferroptosis scores.
Original manuscript (v3.3, section 3.7 / Figure 7B): direction-agnostic
ferroptosis pathway activity elevated in KA hippocampus (P = 0.0055), LDAM score
unchanged (P = 0.61). Caveat from review (Minor 6): the original test pooled the
6/12/24 h arrays into one Wilcoxon (time confounded). Here: per-timepoint and
pooled tests, LDAM / FER_full / pro / anti / net, gsva_like engine (validated
against the R GSVA pipeline in the 70-series reanalysis).
Human->mouse symbol mapping: same capitalization rule as the original pipeline
(R/08_blood_GSE143272_mouse_GSE88992.R, to_mouse function).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, wilcoxon, mannwhitneyu

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "72_reanalysis_legacy")
os.makedirs(OUT, exist_ok=True)

def _walk_score(sorted_vals, hit_mask, tau=1.0):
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

# ---------------- expression ----------------
expr = pd.read_csv(os.path.join(BASE, "data", "GSE88992_expr_by_gene.csv"), index_col=0)
expr.index = expr.index.astype(str)
expr = expr[~expr.index.duplicated(keep="first")]
print("GSE88992 gene-level matrix:", expr.shape)

# sample metadata from column names: saline_6h_rep1 / kainate_12h_rep2 ...
meta = []
for c in expr.columns:
    parts = c.split("_")
    meta.append(dict(sample=c, treatment="KA" if parts[0].lower().startswith("kainate")
                     else "Saline", timepoint=parts[1]))
meta = pd.DataFrame(meta).set_index("sample")
print(meta.groupby(["timepoint", "treatment"]).size())

# ---------------- gene sets (human -> mouse, same rule as original pipeline) ----
gs70 = pd.read_pickle(os.path.join(BASE, "results", "70_reanalysis_ferroptosis",
                                   "cache", "genesets.pkl"))
def to_mouse(g):
    return g[0].upper() + g[1:].lower()

mouse_symbols = set(expr.index)
mouse_upper = {s.upper(): s for s in mouse_symbols}
def map_mouse(h):
    t = to_mouse(h)
    if t in mouse_symbols:
        return t
    return mouse_upper.get(h.upper())

sets = {}
for name in ["LDAM_full", "FER_full", "FER_pro", "FER_anti"]:
    mapped = [map_mouse(g) for g in gs70[name]]
    mapped = sorted({m for m in mapped if m})
    sets[name] = mapped
    print(f"[map] {name}: {len(mapped)}/{len(gs70[name])} present in mouse matrix")

gi = pd.Index(expr.index)
masks = {k: gi.isin(set(v)) for k, v in sets.items()}
scores = gsva_like(expr.values, masks, )
scores["FER_net"] = scores["FER_pro"] - scores["FER_anti"]
scores.index = expr.columns
scores = scores.join(meta)

# ---------------- statistics: per-timepoint + pooled ----------------
rows = []
SC = ["LDAM_full", "FER_full", "FER_pro", "FER_anti", "FER_net"]
for tp in ["6h", "12h", "24h", "pooled"]:
    sub = scores if tp == "pooled" else scores[scores["timepoint"] == tp]
    ka = sub[sub["treatment"] == "KA"]; sa = sub[sub["treatment"] == "Saline"]
    for scol in SC:
        u, p = mannwhitneyu(ka[scol], sa[scol], alternative="two-sided")
        rbc = 2 * u / (len(ka) * len(sa)) - 1
        rows.append(dict(contrast=tp, score=scol, n_KA=len(ka), n_Saline=len(sa),
                         median_KA=ka[scol].median(), median_Saline=sa[scol].median(),
                         rank_biserial_r=rbc, wilcoxon_p=p))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "mouse_KA_directional.tsv"), sep="\t", index=False)
print(res.round(4).to_string(index=False))
scores.to_csv(os.path.join(OUT, "mouse_KA_sample_scores.csv"))

# ---------------- figure ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.6), sharey=False)
titles = ["LDAM", "Ferroptosis (direction-agnostic)", "Pro-ferroptosis (drivers)",
          "Anti-ferroptosis (suppressors)", "Net (pro - anti)"]
for ax, scol, ttl in zip(axes, SC, titles):
    data, pos, cols = [], [], []
    for i, tp in enumerate(["6h", "12h", "24h"]):
        for j, (trt, c) in enumerate([("Saline", "#7BA7BC"), ("KA", "#C0392B")]):
            v = scores[(scores["timepoint"] == tp) & (scores["treatment"] == trt)][scol]
            data.append(v.values); pos.append(i * 3 + j); cols.append(c)
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True,
                    medianprops=dict(color="black", lw=1))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    for p_, v, c in zip(pos, data, cols):
        ax.scatter(np.full(len(v), p_) + np.linspace(-0.12, 0.12, len(v)), v,
                   s=14, color="black", zorder=3)
    sub = res[res["score"] == scol].set_index("contrast")
    ann = "\n".join(f"{tp}: r={sub.loc[tp,'rank_biserial_r']:+.2f}, P={sub.loc[tp,'wilcoxon_p']:.2f}"
                    for tp in ["6h", "12h", "24h"])
    ax.text(0.03, 0.03, ann, transform=ax.transAxes, fontsize=6.2,
            va="bottom", ha="left")
    ax.set_xticks([i * 3 + 0.5 for i in range(3)])
    ax.set_xticklabels(["6h", "12h", "24h"])
    ax.set_title(ttl, fontsize=8.5)
fig.suptitle("GSE88992 mouse kainate hippocampus: direction-corrected ferroptosis scores "
             "(blue = Saline, red = KA; n = 3 per group per timepoint)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(OUT, "Fig_mouse_KA_directional.pdf"), dpi=300, bbox_inches="tight")
print("p72c done.")
