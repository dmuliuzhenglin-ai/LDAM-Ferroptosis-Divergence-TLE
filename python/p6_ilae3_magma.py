"""Phase 6: generalized MAGMA-style pipeline for ILAE2023 (and other METAL-format) sumstats.
Usage:
  python p6_ilae3_magma.py <tbl_path> <outdir> prep          # parse GWAS, assign SNPs to genes, match bim
  python p6_ilae3_magma.py <tbl_path> <outdir> 1 2 3 ...     # gene test per chromosome (resumable)
  python p6_ilae3_magma.py <tbl_path> <outdir> geneset       # competitive gene-set analysis + hub table
Same model as p1c/p1d (SNP-wise mean, Liu-Tang-Zhang approx, 1000G EUR LD, N=503).
"""
import numpy as np, pandas as pd, os, sys, time
from scipy.stats import chi2, ncx2, norm, t as tdist

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
GWASD = os.path.join(BASE, "data", "gwas")
N = 503
ROWB = (N + 3) // 4
UP, DOWN = 35000, 10000

tbl_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
args = sys.argv[3:]

# ---------- liu p-value (identical to p1c) ----------
def liu_p(Q, c1, c2, c3, c4):
    if c2 <= 0:
        return 1.0
    s1 = c3 / c2**1.5
    s2 = c4 / c2**2
    if s1**2 > s2:
        a = 1.0 / (s1 - np.sqrt(max(s1**2 - s2, 1e-300)))
        d = s1 * a**3 - a**2
        l = a**2 - 2 * d
    else:
        a = 1.0 / np.sqrt(s2); d = 0.0; l = 1.0 / s2
    if l <= 0: l = 1e-6
    muQ, sdQ = c1, np.sqrt(2 * c2)
    muX, sdX = l + d, np.sqrt(2 * (l + 2 * d))
    Qn = (Q - muQ) / sdQ * sdX + muX
    if Qn < 0: return 1.0
    return float(ncx2.sf(Qn, l, d))

for m in (1, 5, 50):
    Q = chi2.ppf(0.999, m)
    p = liu_p(Q, m, m, m, m)
    assert abs(p - 0.001) < 5e-5, (m, p)

# ---------- prep stage ----------
def do_prep():
    genes = pd.read_csv(os.path.join(GWASD, "genes_hg19_refGene.csv"))
    # ILAE3 header has whitespace-padded names; Direction/Beta/SE share one tab field.
    # Read only the first 10 tab fields, strip names.
    hdr = pd.read_csv(tbl_path, sep="\t", nrows=0)
    hdr_names = [c.strip() for c in hdr.columns]
    keep_idx = list(range(min(10, len(hdr_names))))
    gw = pd.read_csv(tbl_path, sep="\t", usecols=keep_idx, dtype={"CHR": str})
    gw.columns = [hdr_names[i] for i in keep_idx]
    ncol = "Effective_N" if "Effective_N" in gw.columns else "Weight"
    zcol = "Z-score" if "Z-score" in gw.columns else "Zscore"
    gw = gw[["CHR","BP","MarkerName","Allele1","Allele2","Freq1",ncol,zcol,"P-value"]]
    gw.columns = ["CHR","BP","MarkerName","Allele1","Allele2","Freq1","N","Z","P"]
    gw = gw.dropna(subset=["P","MarkerName","CHR","BP"])
    gw = gw[gw["MarkerName"].str.startswith("rs")]
    gw = gw[(gw["P"] > 0) & (gw["P"] <= 1)]
    gw["CHR"] = pd.to_numeric(gw["CHR"], errors="coerce")
    gw = gw.dropna(subset=["CHR"]); gw["CHR"] = gw["CHR"].astype(int)
    gw = gw[gw["CHR"].between(1, 22)]
    gw["BP"] = gw["BP"].astype(np.int64)
    gw = gw.drop_duplicates(subset=["MarkerName"])
    print("gwas snps:", len(gw), flush=True)

    recs = []
    for chrom, gsub in genes.groupby("chr"):
        ssub = gw[gw["CHR"] == chrom]
        if len(ssub) == 0: continue
        bp = ssub["BP"].values
        order = np.argsort(bp)
        bp_s = bp[order]
        idx = ssub.index.values[order]
        for _, g in gsub.iterrows():
            lo = np.searchsorted(bp_s, g["start"] - UP)
            hi = np.searchsorted(bp_s, g["end"] + DOWN, side="right")
            if hi > lo:
                sel = ssub.loc[idx[lo:hi], ["MarkerName","CHR","BP","N","Z","P"]]
                sel = sel.assign(symbol=g.symbol)
                recs.append(sel)
    sg = pd.concat(recs, ignore_index=True)
    sg.to_csv(os.path.join(outdir, "snps_in_genes.csv"), index=False)
    print("snp-gene pairs:", len(sg), "genes with >=1 SNP:", sg["symbol"].nunique(), flush=True)

    # bim match via precomputed full index
    bi = pd.read_csv(os.path.join(GWASD, "bim_full_index.csv"))
    need = pd.DataFrame({"rsid": sg["MarkerName"].unique()})
    bm = need.merge(bi, on="rsid", how="inner")
    chrtab = sg[["MarkerName","CHR"]].drop_duplicates(subset=["MarkerName"])
    bm = bm.merge(chrtab.rename(columns={"MarkerName":"rsid"}), on="rsid", how="left")
    bm = bm.rename(columns={"CHR":"chr"})
    bm.to_csv(os.path.join(outdir, "bim_match.csv"), index=False)
    print("bim matched:", len(bm), flush=True)

# ---------- gene test stage ----------
def do_chrom(chroms):
    sg = pd.read_csv(os.path.join(outdir, "snps_in_genes.csv"))
    bm = pd.read_csv(os.path.join(outdir, "bim_match.csv"))
    sg["z"] = sg["Z"]
    miss = sg["z"].isna()
    sg.loc[miss, "z"] = -norm.isf(sg.loc[miss, "P"] / 2)
    sg = sg.dropna(subset=["z"])

    lut = np.full((256, 4), -1, dtype=np.int8)
    for b in range(256):
        for j in range(4):
            c = (b >> (2 * j)) & 3
            lut[b, j] = {0: 0, 2: 1, 3: 2, 1: -1}[c]
    bed = np.memmap(os.path.join(BASE, "g1000_eur", "g1000_eur.bed"),
                    dtype=np.uint8, mode="r")

    for chrom in chroms:
        outcsv = os.path.join(outdir, f"gene_p_chr{chrom}.csv")
        if os.path.exists(outcsv):
            print(f"chr{chrom} done, skip", flush=True); continue
        t0 = time.time()
        bm_c = bm[bm["chr"] == chrom]
        if len(bm_c) == 0: continue
        offs = 3 + bm_c["bim_row"].values.astype(np.int64) * ROWB
        raw = np.vstack([bed[o:o + ROWB] for o in offs])
        G = lut[raw].reshape(len(bm_c), ROWB * 4)[:, :N].astype(np.float32)
        del raw
        rs2loc = pd.Series(np.arange(len(bm_c)), index=bm_c["rsid"].values)
        Gf = np.where(G < 0, np.nan, G)
        mu = np.nanmean(Gf, axis=1, keepdims=True)
        sd = np.nanstd(Gf, axis=1, keepdims=True)
        sd[sd == 0] = np.nan
        X = np.where(np.isnan(Gf), 0.0, (Gf - mu) / sd)
        keep = ~np.isnan(sd.ravel())
        del G, Gf
        sg_c = sg[sg["CHR"] == chrom]
        res, skipped = [], []
        for sym, gdf in sg_c.groupby("symbol"):
            if len(gdf) > 20000:
                skipped.append(sym); continue
            loc = rs2loc.reindex(gdf["MarkerName"].values)
            ok = loc.notna().values
            if ok.sum() == 0: continue
            mask = keep[loc.values[ok].astype(int)]
            li = loc.values[ok].astype(int)[mask]
            z = gdf["z"].values[ok][mask]
            if len(li) == 0: continue
            m = len(li)
            if m == 1:
                p = float(chi2.sf(z[0]**2, 1)); T = z[0]**2
            else:
                Xg = X[li]
                R = (Xg @ Xg.T) / (N - 1)
                T = float(np.sum(z * z))
                R2 = R @ R
                c1 = float(np.trace(R)); c2 = float(np.sum(R * R))
                c3 = float(np.sum(R * R2)); c4 = float(np.sum(R2 * R2))
                p = liu_p(T, c1, c2, c3, c4)
            res.append((sym, chrom, m, T, p))
        pd.DataFrame(res, columns=["symbol","chr","nSNP","T","P"]).to_csv(outcsv, index=False)
        print(f"chr{chrom}: {len(res)} genes, {len(skipped)} skipped, {time.time()-t0:.0f}s", flush=True)

# ---------- geneset stage ----------
def do_geneset():
    import glob
    gp = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(outdir, "gene_p_chr*.csv"))],
                   ignore_index=True)
    gp["P"] = gp["P"].clip(1e-300, 1.0)
    gp["Zg"] = norm.isf(gp["P"])
    gp = gp[np.isfinite(gp["Zg"])].reset_index(drop=True)
    print("total genes tested:", len(gp))

    sets = {}
    sets["LDAM"] = pd.read_csv(os.path.join(BASE, "genesets", "LDAM_geneset.txt"), header=None)[0].str.strip().tolist()
    sets["Ferroptosis"] = pd.read_csv(os.path.join(BASE, "genesets", "Ferroptosis_geneset.txt"), header=None)[0].str.strip().tolist()
    bmset = pd.read_csv(os.path.join(BASE, "results", "03_WGCNA_LDAM_hub_module_genes.csv"))
    sets["WGCNA_brown"] = bmset["gene"].astype(str).str.strip().tolist()

    rows = []
    for name, members in sets.items():
        ind = gp["symbol"].isin(set(members)).astype(float).values
        n_in = int(ind.sum())
        Xd = np.column_stack([np.ones(len(gp)), ind, np.log(gp["nSNP"].values)])
        y = gp["Zg"].values
        beta, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
        resid = y - Xd @ beta
        dof = len(y) - Xd.shape[1]
        s2 = resid @ resid / dof
        covb = s2 * np.linalg.inv(Xd.T @ Xd)
        se = np.sqrt(covb[1, 1])
        tstat = beta[1] / se
        p_one = tdist.sf(tstat, dof)
        rows.append(dict(set=name, n_genes_in_set=len(members), n_tested=n_in,
                         BETA=beta[1], SE=se, T=tstat, P=p_one))
        print(name, rows[-1])
    res = pd.DataFrame(rows).sort_values("P")
    p = res["P"].values
    q = p * len(p) / (np.argsort(np.argsort(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res["FDR_BH"] = np.minimum(q, 1.0)
    res.to_csv(os.path.join(outdir, "geneset_competitive_results.csv"), index=False)

    hubs = ["LPCAT2","S100A10","CD9","SYNGR2","LGALS3"]
    hub = gp[gp["symbol"].isin(hubs)].copy()
    hub["bonf_all_genes"] = (hub["P"] * len(gp)).clip(upper=1.0)
    hub.to_csv(os.path.join(outdir, "hub_genes_genelevel_results.csv"), index=False)
    print(hub.to_string(index=False))

    gp.sort_values("P").to_csv(os.path.join(outdir, "all_genes_results.csv.gz"),
                               index=False, compression="gzip")
    print("top genes genome-wide:")
    print(gp.nsmallest(10, "P")[["symbol","chr","nSNP","P"]].to_string(index=False))

# ---------- dispatch ----------
if args and args[0] == "prep":
    do_prep()
elif args and args[0] == "geneset":
    do_geneset()
else:
    do_chrom([int(x) for x in args])
