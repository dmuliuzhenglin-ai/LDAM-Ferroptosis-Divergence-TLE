# -*- coding: utf-8 -*-
"""
p72b: rat lithium-pilocarpine SE spatial time series (GSE301260, 16 sections,
D5/D10/D20/D40) re-scored with direction-corrected ferroptosis sets.
Original manuscript (v3.3, section 3.30): direction-agnostic ferroptosis score
rank-biserial r (SE vs CTRL) = +0.16 (D5), -0.65 (D10), +0.003 (D20), +0.21 (D40);
the "day-10 trough" narrative underpinned the "lipid loading precedes ferroptosis"
timeline. Recompute with pro / anti / net arms.
Pipeline identical to scripts/p31_spatial_rat.py (QC, normalization,
scanpy score_genes ctrl_size=50, ortholog mapping via cached map + fallbacks).
"""
import json, gzip, os
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
from scipy import sparse, stats

ROOT = Path(r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究")
DATA = ROOT / "data" / "spatial" / "GSE301260"
SOFT = ROOT / "data" / "spatial" / "GSE301260.soft.txt"
OUT66 = ROOT / "results" / "66_spatial_rat"
OUT = ROOT / "results" / "72_reanalysis_legacy"
OUT.mkdir(exist_ok=True)

def parse_soft(path):
    meta, cur = {}, None
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("^SAMPLE"):
            cur = line.split("=")[1].strip(); meta[cur] = {}
        elif cur and line.startswith("!Sample_characteristics"):
            v = line.split("=", 1)[1].strip()
            if ":" in v:
                k, val = v.split(":", 1)
                meta[cur][k.strip().lower()] = val.strip()
    return meta

def read_positions(path):
    with gzip.open(path, "rt") as f:
        first = f.readline()
    if first.startswith("barcode"):
        pos = pd.read_csv(path)
    else:
        cols = ["barcode", "in_tissue", "array_row", "array_col",
                "pxl_col_in_fullres", "pxl_row_in_fullres"]
        pos = pd.read_csv(path, header=None, names=cols)
    return pos

def load_sample(prefix):
    with gzip.open(f"{prefix}_matrix.mtx.gz", "rb") as f:
        mat = scipy.io.mmread(f)
    X = sparse.csr_matrix(mat).T.tocsr()
    feats = pd.read_csv(f"{prefix}_features.tsv.gz", sep="\t", header=None,
                        names=["id", "symbol", "ftype"])
    bc = pd.read_csv(f"{prefix}_barcodes.tsv.gz", header=None, names=["barcode"])
    pos = read_positions(f"{prefix}_tissue_positions_list.csv.gz")
    ad = sc.AnnData(X=X, obs=bc.set_index("barcode"), var=feats.set_index("symbol"))
    ad.var_names_make_unique()
    pos = pos.set_index("barcode")
    ad.obs = ad.obs.join(pos[["in_tissue"]])
    ad = ad[ad.obs["in_tissue"] == 1].copy()
    return ad

def qc_normalize(ad):
    ad.var["mt"] = ad.var_names.str.match(r"(?i)^mt[-_]")
    sc.pp.calculate_qc_metrics(ad, qc_vars=["mt"], inplace=True)
    sc.pp.filter_cells(ad, min_genes=200)
    sc.pp.filter_genes(ad, min_cells=3)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad

def rank_biserial(x, y):
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return u, p, 2 * u / (len(x) * len(y)) - 1

# ---------------- load ----------------
soft = parse_soft(SOFT)
qc_meta = pd.read_csv(OUT66 / "sample_qc.csv").set_index("sample")  # reliable metadata
ads = {}
for m in sorted(DATA.glob("*_matrix.mtx.gz")):
    prefix = m.name.replace("_matrix.mtx.gz", "")
    gsm = prefix.split("_")[0]
    if not all((DATA / f"{prefix}_{s}").exists() for s in
               ("barcodes.tsv.gz", "features.tsv.gz")):
        print("skip (incomplete):", prefix); continue
    meta = soft.get(gsm, {})
    ad = qc_normalize(load_sample(DATA / prefix))
    ad.obs["sample"] = prefix
    # metadata from the QC table of the original pipeline (soft parse fallback)
    ad.obs["treatment"] = qc_meta.loc[prefix, "treatment"] if prefix in qc_meta.index \
        else meta.get("treatment", "?")
    ad.obs["timepoint"] = qc_meta.loc[prefix, "timepoint"] if prefix in qc_meta.index \
        else meta.get("timepoint", "?")
    ads[prefix] = ad
print(f"loaded {len(ads)} samples")

# ---------------- gene sets + ortholog mapping ----------------
gs70 = pd.read_pickle(ROOT / "results" / "70_reanalysis_ferroptosis" / "cache" / "genesets.pkl")
human_sets = {k: gs70[k] for k in ["LDAM_full", "FER_full", "FER_pro", "FER_anti"]}

rat_symbols = set()
for ad in ads.values():
    rat_symbols |= set(ad.var_names)
rat_lower = {}
for s in rat_symbols:
    rat_lower.setdefault(s.lower(), s)
cache = json.loads((OUT66 / "ortholog_map.json").read_text(encoding="utf-8"))

def map_gene(h):
    if h in cache and cache[h] in rat_symbols:
        return cache[h]
    if h in rat_symbols:
        return h
    t = h.capitalize()
    if t in rat_symbols:
        return t
    return rat_lower.get(h.lower())

rat_sets, cov = {}, {}
for name, genes in human_sets.items():
    mapped = [map_gene(g) for g in genes]
    mapped = [m for m in mapped if m]
    rat_sets[name] = sorted(set(mapped))
    cov[name] = (len(rat_sets[name]), len(genes))
    print(f"[ortho] {name}: {len(rat_sets[name])}/{len(genes)}")

# ---------------- per-spot scoring ----------------
frames = []
for prefix, ad in ads.items():
    for name, genes in rat_sets.items():
        g_use = [g for g in genes if g in ad.var_names]
        sc.tl.score_genes(ad, g_use, score_name=f"s_{name}", ctrl_size=50,
                          random_state=0)
    df = ad.obs[["sample", "treatment", "timepoint"]].copy()
    df["barcode"] = [b.split("|")[-1] for b in ad.obs_names]
    for name in rat_sets:
        df[f"score_{name}"] = ad.obs[f"s_{name}"].values
    df["score_FER_net"] = df["score_FER_pro"] - df["score_FER_anti"]
    frames.append(df.reset_index(drop=True))
spot = pd.concat(frames, ignore_index=True)

# join region annotations from the original parquet
orig = pd.read_parquet(OUT66 / "spot_scores_regions.parquet")
key = ["sample", "barcode"]
spot = spot.merge(orig[key + ["region", "hippocampus_like", "score_Microglia",
                              "score_Ferroptosis"]].rename(
                      columns={"score_Ferroptosis": "score_Ferroptosis_orig"}),
                  on=key, how="left")
print("merged:", spot.shape, "missing region:", spot["region"].isna().sum())

# per-sample microglia top quartile (as in p31)
spot["mg_top_q"] = False
for smp, sub in spot.groupby("sample"):
    q = sub["score_Microglia"].quantile(0.75)
    spot.loc[sub.index, "mg_top_q"] = sub["score_Microglia"] >= q

# ---------------- timecourse statistics ----------------
SCORES = ["score_LDAM_full", "score_FER_full", "score_FER_pro", "score_FER_anti",
          "score_FER_net", "score_Ferroptosis_orig"]
strata = {"all_spots": spot.index == spot.index,
          "hippocampus_like": spot["hippocampus_like"] == True,
          "microglia_top_quartile": spot["mg_top_q"]}
rows = []
for tp in ["D5", "D10", "D20", "D40"]:
    sub = spot[spot["timepoint"] == tp]
    for sname, smask in strata.items():
        ssub = sub[smask[sub.index]]
        se = ssub[ssub["treatment"] == "SE"]
        ct = ssub[ssub["treatment"] == "CTRL"]
        for scol in SCORES:
            u, p, rbc = rank_biserial(se[scol].values, ct[scol].values)
            se_med = se.groupby("sample")[scol].median()
            ct_med = ct.groupby("sample")[scol].median()
            balanced = (se_med.min() > ct_med.max()) or (ct_med.min() > se_med.max())
            rows.append(dict(timepoint=tp, stratum=sname, score=scol,
                             n_se=len(se), n_ctrl=len(ct),
                             median_se=se[scol].median(), median_ctrl=ct[scol].median(),
                             rank_biserial_r=rbc, mannwhitney_p=p,
                             sample_medians_se=";".join(f"{v:.4f}" for v in se_med),
                             sample_medians_ctrl=";".join(f"{v:.4f}" for v in ct_med),
                             balanced_2v2_separation=bool(balanced)))
res = pd.DataFrame(rows)
res.to_csv(OUT / "rat_timecourse_directional.tsv", sep="\t", index=False)
spot.to_parquet(OUT / "rat_spot_scores_directional.parquet", index=False)

# parity check vs manuscript: original ferroptosis score at D10, all spots
chk = res[(res["score"] == "score_Ferroptosis_orig") & (res["stratum"] == "all_spots")]
print(chk[["timepoint", "rank_biserial_r"]].to_string(index=False))

# ---------------- figure ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))
panels = [("score_Ferroptosis_orig", "A  Original ferroptosis (direction-agnostic)"),
          ("score_FER_pro", "B  Pro-ferroptosis (drivers)"),
          ("score_FER_anti", "C  Anti-ferroptosis (suppressors)"),
          ("score_FER_net", "D  Net score (pro - anti)")]
strata_style = {"all_spots": ("black", "-", "all spots"),
                "hippocampus_like": ("#2C5F8A", "--", "hippocampus-like"),
                "microglia_top_quartile": ("#C0392B", ":", "microglia top-quartile")}
tps = ["D5", "D10", "D20", "D40"]
for ax, (scol, ttl) in zip(axes.ravel(), panels):
    for sname, (c, ls, lab) in strata_style.items():
        sub = res[(res["score"] == scol) & (res["stratum"] == sname)].set_index("timepoint").loc[tps]
        ax.plot(range(4), sub["rank_biserial_r"], marker="o", ms=4, color=c, ls=ls, label=lab)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(tps)
    ax.set_ylabel("rank-biserial r (SE vs CTRL)")
    ax.set_title(ttl, fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="best")
fig.suptitle("GSE301260 rat SE time series, direction-corrected ferroptosis scores\n(manuscript original: D5 +0.16, D10 -0.65, D20 +0.003, D40 +0.21)",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / "Fig_rat_timecourse_directional.pdf", dpi=300, bbox_inches="tight")
print("p72b done.")
