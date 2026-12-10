"""B4: hub-protein pQTL -> epilepsy Mendelian randomization.
Exposure: deCODE pQTL (OpenGWAS prot-c-*) for LPCAT2, S100A10, CD9, SYNGR2 (+LGALS3 replicate).
Outcomes: ILAE2018 all epilepsy (ieu-b-8) and focal epilepsy (ieu-b-10).
Instruments: pQTL P<5e-8, clumped r2<0.1 (250kb, 1000G EUR). Wald ratio if 1 SNP, IVW otherwise.
Token read from env OPENGWAS_JWT (never written to disk).
Outputs: results/54_hub_pQTL_MR/
"""
import os, sys, json, time
import numpy as np, pandas as pd
import requests

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
OUT = os.path.join(BASE, "results", "54_hub_pQTL_MR")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, "scripts"))
from mr_coloc_utils import clump, wald_ratio, ivw

API = "https://api.opengwas.io/api"
TOKEN = os.environ.get("OPENGWAS_JWT")
assert TOKEN, "set OPENGWAS_JWT"
HDR = {"Authorization": f"Bearer {TOKEN}"}
GENES = ["LGALS3", "LPCAT2", "S100A10", "CD9", "SYNGR2"]
OUTCOMES = {"all_epilepsy_ILAE2018": "ieu-b-8", "focal_epilepsy_ILAE2018": "ieu-b-10"}

def get(url, params=None, tries=3):
    for i in range(tries):
        r = requests.get(url, headers=HDR, params=params, timeout=120)
        if r.status_code == 429:
            time.sleep(20 * (i + 1)); continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"429 persists: {url}")

def post(url, payload, tries=3):
    for i in range(tries):
        r = requests.post(url, headers=HDR, json=payload, timeout=180)
        if r.status_code == 429:
            time.sleep(20 * (i + 1)); continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"429 persists: {url}")

# --- 1. map genes to prot-c ids via full gwasinfo list (cached) ---
# --- dataset map (verified against OpenGWAS gwasinfo, 2026-10-15) ---
# LGALS3: deCODE pQTL prot-c-3066_12_1 ("Galectin-3"); not in eQTLGen via OpenGWAS.
# Other hubs: eQTLGen whole-blood cis/trans eQTL (eqtl-a-ENSG*).
DATASETS = {
    "LGALS3":  ("prot-c-3066_12_1", "pQTL_deCODE"),
    "LPCAT2":  ("eqtl-a-ENSG00000087253", "eQTL_eQTLGen_blood"),
    "S100A10": ("eqtl-a-ENSG00000197747", "eQTL_eQTLGen_blood"),
    "CD9":     ("eqtl-a-ENSG00000010278", "eQTL_eQTLGen_blood"),
    "SYNGR2":  ("eqtl-a-ENSG00000108639", "eQTL_eQTLGen_blood"),
}

rows_all = []
for gene, (pid, layer) in DATASETS.items():
    # instruments: tophits endpoint; 5e-8, fallback 1e-5 if <3 SNPs (disclosed in Methods)
    pthr = 5e-8
    assoc = post(f"{API}/tophits", {"id": [pid], "pval": pthr, "clump": 0})
    assoc = assoc.get(pid, []) if isinstance(assoc, dict) else assoc
    if len(assoc) < 3:
        assoc2 = post(f"{API}/tophits", {"id": [pid], "pval": 1e-5, "clump": 0})
        assoc2 = assoc2.get(pid, []) if isinstance(assoc2, dict) else assoc2
        if len(assoc2) > len(assoc):
            assoc, pthr = assoc2, 1e-5
    if not assoc:
        rows_all.append(dict(gene=gene, prot_id=pid, status="no SNP at P<1e-5"))
        continue
    iv = pd.DataFrame(assoc)
    iv = iv.rename(columns={"rsid": "SNP", "nea": "oa"})
    iv = clump(iv, pcol="p", chr_col="chr", pos_col="position", r2_thr=0.1)
    iv.to_csv(os.path.join(OUT, f"{gene}_{pid}_instruments.csv"), index=False)
    print(gene, pid, "instruments:", len(iv), f"(P<{pthr})", flush=True)
    for oname, oid in OUTCOMES.items():
        snps = iv["SNP"].tolist()
        try:
            out_assoc = post(f"{API}/associations", {"id": [oid], "variant": snps})
            if isinstance(out_assoc, dict):
                out_assoc = out_assoc.get(oid, [])
        except Exception as e:
            rows_all.append(dict(gene=gene, prot_id=pid, outcome=oname, status=f"outcome fetch failed: {e}"))
            continue
        od = pd.DataFrame(out_assoc).rename(columns={"rsid": "SNP", "nea": "oa"})
        m = iv.merge(od, on="SNP", suffixes=("_exp", "_out"))
        # harmonise: align outcome beta to exposure effect allele
        recs = []
        for _, r in m.iterrows():
            ea, oa = str(r["ea_exp"]).upper(), str(r["oa_exp"]).upper()
            ea_o, oa_o = str(r["ea_out"]).upper(), str(r["oa_out"]).upper()
            bx, by, sx, sy = r["beta_exp"], r["beta_out"], r["se_exp"], r["se_out"]
            if {ea, oa} != {ea_o, oa_o}:
                continue
            if ea_o == oa:
                by = -by
            recs.append((r["SNP"], bx, sx, by, sy))
        if not recs:
            rows_all.append(dict(gene=gene, prot_id=pid, outcome=oname, status="no harmonisable SNP"))
            continue
        hr = pd.DataFrame(recs, columns=["SNP", "bx", "sx", "by", "sy"])
        hr.to_csv(os.path.join(OUT, f"{gene}_{pid}_{oname}_harmonised.csv"), index=False)
        if len(hr) == 1:
            b, se, p = wald_ratio(hr.bx[0], hr.sx[0], hr.by[0], hr.sy[0])
            rows_all.append(dict(gene=gene, prot_id=pid, outcome=oname, n_snp=1,
                                 method="wald", beta=b, se=se, p=p, status="ok"))
        else:
            r = ivw(hr.bx.values, hr.sx.values, hr.by.values, hr.sy.values)
            rows_all.append(dict(gene=gene, prot_id=pid, outcome=oname, n_snp=len(hr),
                                 method="ivw", beta=r["b"], se=r["se"], p=r["p"],
                                 Q=r["Q"], Q_p=r["Q_p"], status="ok"))
        print(gene, oname, rows_all[-1], flush=True)
        time.sleep(2)

res = pd.DataFrame(rows_all)
res["layer"] = res["gene"].map({g: v[1] for g, v in DATASETS.items()})
ok = res[res["status"] == "ok"].copy()
if len(ok):
    ok["fdr"] = np.minimum(ok["p"] * len(ok) / (ok["p"].rank()), 1.0)
res = res.merge(ok[["gene", "outcome", "fdr"]], on=["gene", "outcome"], how="left")
res.to_csv(os.path.join(OUT, "hub_pqtl_mr_results.csv"), index=False)
print(res.to_string(index=False))
print("B4_DONE")
