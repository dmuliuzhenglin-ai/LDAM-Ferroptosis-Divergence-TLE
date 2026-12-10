# p74c — M3: MAGMA arm-decomposition re-analysis.
# Reviewer: 'the genetic signal may reflect one arm (or the 63-gene overlap) rather than two programs.'
# Competitive linear regression Z ~ 1 + in_set + log(nSNP), one-sided (greater) t-test,
# per phenotype, for 7 sets: LDAM_full, LDAM_noOverlap, FER_full, FER_pro, FER_anti,
# shared63, WGCNA_brown. Phenotypes (4, all with gene-level files on disk):
#   ILAE 2018 all-epilepsy (results/41_MAGMA), ILAE 2023 all / focal / focal-HS (results/51_ILAE2023_MAGMA).
# Original values to reproduce (pipeline validation):
#   2018-all LDAM beta=0.1366 P=0.00693 (313/353); FER beta=0.0711 P=0.01007 (1062/1301);
#   2023 focal-HS LDAM beta=0.120 P=0.0128; FER null throughout 2023.
# FDR: BH across the 7 sets within each phenotype.
import pickle, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8})

BASE = Path(r'C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究')
OUT = BASE / 'results' / '74_reanalysis_topreview'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = BASE / 'results' / '70_reanalysis_ferroptosis' / 'cache'

with open(CACHE / 'genesets.pkl', 'rb') as f:
    gs = pickle.load(f)
shared63 = sorted(set(gs['LDAM_full']) & set(gs['FER_full']))
brown = pd.read_csv(BASE / 'results' / '03_WGCNA_LDAM_hub_module_genes.csv')
brown_genes = sorted(brown['gene'].astype(str).str.upper().unique())
print(f'brown module: {len(brown_genes)} genes')

SETS = [('LDAM_full', set(gs['LDAM_full'])), ('LDAM_noOverlap', set(gs['LDAM_noOverlap'])),
        ('FER_full', set(gs['FER_full'])), ('FER_pro', set(gs['FER_pro'])), ('FER_anti', set(gs['FER_anti'])),
        ('shared63', set(shared63)), ('WGCNA_brown', set(brown_genes))]

PHENOTYPES = [
    ('2018 all-epilepsy', BASE / 'results' / '41_MAGMA'),
    ('2023 all-epilepsy', BASE / 'results' / '51_ILAE2023_MAGMA' / 'all_epilepsy'),
    ('2023 focal', BASE / 'results' / '51_ILAE2023_MAGMA' / 'focal_epilepsy'),
    ('2023 focal-HS', BASE / 'results' / '51_ILAE2023_MAGMA' / 'focal_HS'),
]


def load_gene_p(folder: Path) -> pd.DataFrame:
    frames = [pd.read_csv(fp) for fp in sorted(folder.glob('gene_p_chr*.csv'),
              key=lambda p: int(p.stem.replace('gene_p_chr', '')))]
    df = pd.concat(frames, ignore_index=True)
    df['symbol'] = df['symbol'].astype(str).str.upper()
    df = df[np.isfinite(df['P'])].copy()
    # P=1.0 -> Z=-inf; original pipeline kept only genes with finite Z (24,841 of 25,604)
    df = df[(df['P'] > 0) & (df['P'] < 1)].copy()
    df['P'] = df['P'].clip(lower=1e-300)
    df['Z'] = stats.norm.isf(df['P'])
    df['log_nSNP'] = np.log(df['nSNP'])
    return df


def competitive(df: pd.DataFrame, genes: set) -> dict:
    """Z ~ 1 + in_set + log(nSNP); one-sided p for in_set > 0 (OLS, HC0)."""
    in_set = df['symbol'].isin(genes).astype(float).values
    n_tested = int(in_set.sum())
    X = np.column_stack([np.ones(len(df)), in_set, df['log_nSNP'].values])
    y = df['Z'].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(df) - X.shape[1]
    sigma2 = resid @ resid / dof
    covb = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(covb[1, 1])
    t = beta[1] / se
    p = stats.t.sf(t, dof)
    return {'n_set': len(genes), 'n_tested': n_tested, 'beta': beta[1], 'se': se, 't': t, 'P': p}


rows = []
gene_p_cache = {}
for ph_name, folder in PHENOTYPES:
    df = load_gene_p(folder)
    gene_p_cache[ph_name] = df
    print(f'\n=== {ph_name}: {len(df)} genes ===')
    for sname, sgenes in SETS:
        r = competitive(df, sgenes)
        r.update({'phenotype': ph_name, 'set': sname})
        rows.append(r)
        print(f"  {sname:15s} tested {r['n_tested']:4d}/{r['n_set']:4d}  beta={r['beta']:+.4f}  SE={r['se']:.4f}  P={r['P']:.4g}")

res = pd.DataFrame(rows)
# BH FDR within phenotype across the 7 sets
res['q'] = np.nan
for ph in res['phenotype'].unique():
    m = res['phenotype'] == ph
    p = res.loc[m, 'P'].values
    order = np.argsort(p)
    ranks = np.empty_like(order); ranks[order] = np.arange(1, len(p) + 1)
    q = p * len(p) / ranks
    # enforce monotonicity
    q_sorted = np.minimum.accumulate(q[order][::-1])[::-1]
    q[order] = q_sorted
    res.loc[m, 'q'] = np.minimum(q, 1.0)
res = res[['phenotype', 'set', 'n_set', 'n_tested', 'beta', 'se', 't', 'P', 'q']]
res.to_csv(OUT / 'm3_magma_arm_decomposition.tsv', sep='\t', index=False)

# ---- pipeline validation against stored original values ----
print('\n--- validation vs original stored values ---')
orig2018 = pd.read_csv(BASE / 'results' / '41_MAGMA' / 'geneset_competitive_results.csv')
for sname, col_orig in [('LDAM_full', 'LDAM'), ('FER_full', 'Ferroptosis')]:
    new = res[(res.phenotype == '2018 all-epilepsy') & (res.set == sname)].iloc[0]
    old = orig2018[orig2018.set == col_orig].iloc[0]
    print(f"2018 {sname}: beta new {new.beta:.6f} vs old {old.BETA:.6f} | P new {new.P:.6g} vs old {old.P:.6g} | tested {new.n_tested} vs {old.n_tested}")
orig23 = pd.read_csv(BASE / 'results' / '51_ILAE2023_MAGMA' / 'focal_HS' / 'geneset_competitive_results.csv')
print('2023 focal-HS original sets:', orig23.to_string())

# ---- forest plot: beta +- 1.96 SE, 4 phenotypes x 7 sets ----
set_order = ['LDAM_full', 'LDAM_noOverlap', 'WGCNA_brown', 'shared63', 'FER_full', 'FER_pro', 'FER_anti']
colors = {'LDAM_full': '#1f77b4', 'LDAM_noOverlap': '#6baed6', 'WGCNA_brown': '#999999',
          'shared63': '#9467bd', 'FER_full': '#d62728', 'FER_pro': '#e6550d', 'FER_anti': '#2ca02c'}
fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.2), sharey=True)
for ax, (ph_name, _) in zip(axes, PHENOTYPES):
    sub = res[res.phenotype == ph_name].set_index('set').loc[set_order]
    ypos = np.arange(len(set_order))[::-1]
    for y, (sname, r) in zip(ypos, sub.iterrows()):
        sig = r.q < 0.05
        ax.errorbar(r.beta, y, xerr=1.96 * r.se, fmt='o', ms=5 if sig else 4,
                    color=colors[sname], ecolor=colors[sname],
                    alpha=1.0 if sig else 0.35, capsize=2, lw=1)
    ax.axvline(0, color='#666666', lw=0.6, ls='--')
    ax.set_title(ph_name, fontsize=9)
    ax.set_xlabel('competitive β (±95% CI)')
    ax.set_yticks(ypos)
    if ax is axes[0]:
        ax.set_yticklabels(set_order)
axes[0].set_xlim(left=min(-0.15, axes[0].get_xlim()[0]))
fig.suptitle('M3 — MAGMA competitive gene-set tests, arm decomposition', fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / 'Fig_M3_magma_arm_decomposition.pdf', dpi=300)
fig.savefig(OUT / 'Fig_M3_magma_arm_decomposition.png', dpi=300)
print('\nSaved m3_magma_arm_decomposition.tsv + Fig_M3 pdf/png')
