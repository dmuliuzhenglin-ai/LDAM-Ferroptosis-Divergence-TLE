# -*- coding: utf-8 -*-
"""
p74b — M2: human spatial transcriptomics (GSE288888, CTRL A18-43 vs MTLE-HS 276A),
direction-resolved ferroptosis arm decomposition.
Reviewer: 'the human spatial claim (§3.29 / Fig S19) used the direction-agnostic
ferroptosis score; which arm carries the +0.78 / +0.64 effects, and does the
within-slice LDAM coupling survive directional decomposition?'
Original values to reproduce (n=1 vs 1, effect sizes only):
  FER rbc = +0.78 (all spots), +0.64 (microglia top quartile);
  LDAM rbc = +0.65 / +0.45;
  within-slice rho(LDAM, microglial enrichment): CTRL 0.26 -> HS 0.07.
Layers: (a) all spots, (b) microglia-enrichment top quartile per slice,
(c) GraphST CA1-like domain (operationalized: domain with max mean z(RGS14)).
"""
import pickle, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
from scipy import sparse, stats

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8})

ROOT = Path(r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究")
DATA = ROOT / 'data' / 'spatial' / 'GSE288888'
OUT = ROOT / 'results' / '74_reanalysis_topreview'
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = {'CTRL': 'GSM8778056_A18-43', 'HS': 'GSM8778057_276A'}


def load_sample(prefix):
    with (DATA / f'{prefix}_matrix.mtx.gz').open('rb') as f:
        import gzip
        mat = scipy.io.mmread(gzip.GzipFile(fileobj=f))
    X = sparse.csr_matrix(mat).T.tocsr()
    feats = pd.read_csv(DATA / f'{prefix}_features.tsv.gz', sep='\t', header=None,
                        names=['id', 'symbol', 'ftype'])
    bc = pd.read_csv(DATA / f'{prefix}_barcodes.tsv.gz', header=None, names=['barcode'])
    pos = pd.read_csv(DATA / f'{prefix}_tissue_positions.csv.gz')
    pos.columns = [c.lower() for c in pos.columns]
    ad = sc.AnnData(X=X, obs=bc.set_index('barcode'), var=feats.set_index('symbol'))
    ad.var_names_make_unique()
    ad.obs = ad.obs.join(pos.set_index('barcode')[['in_tissue', 'array_row', 'array_col']])
    ad = ad[ad.obs['in_tissue'] == 1].copy()
    return ad


def qc_normalize(ad):
    ad.var['mt'] = ad.var_names.str.match(r'(?i)^mt[-_]')
    sc.pp.calculate_qc_metrics(ad, qc_vars=['mt'], inplace=True)
    sc.pp.filter_cells(ad, min_genes=200)
    sc.pp.filter_genes(ad, min_cells=3)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad


def rank_biserial(x, y):
    u, p = stats.mannwhitneyu(x, y, alternative='two-sided')
    return 2 * u / (len(x) * len(y)) - 1


# ---------------- load + score ----------------
with open(ROOT / 'results' / '70_reanalysis_ferroptosis' / 'cache' / 'genesets.pkl', 'rb') as f:
    gs = pickle.load(f)

ads, scored = {}, {}
for tag, prefix in SAMPLES.items():
    ad = qc_normalize(load_sample(prefix))
    present = set(ad.var_names)
    for sname in ['LDAM_full', 'FER_full', 'FER_pro', 'FER_anti']:
        genes = sorted(g for g in gs[sname] if g in present)
        sc.tl.score_genes(ad, genes, ctrl_size=50, random_state=0,
                          score_name=f'score_{sname}')
        print(f'{tag} {sname}: {len(genes)}/{len(gs[sname])} genes present')
    ad.obs['score_FER_net'] = ad.obs['score_FER_pro'] - ad.obs['score_FER_anti']
    ads[tag] = ad
    df = ad.obs[['array_row', 'array_col', 'score_LDAM_full', 'score_FER_full',
                 'score_FER_pro', 'score_FER_anti', 'score_FER_net']].copy()
    df.index = df.index + '-' + tag  # match 65_spatial_human barcode suffix
    scored[tag] = df

# join original-pipeline microglia_enrichment + GraphST domains
for tag in SAMPLES:
    s65 = pd.read_csv(ROOT / 'results' / '65_spatial_human' / f'spot_scores_{tag}.csv',
                      usecols=['barcode', 'microglia_enrichment']).set_index('barcode')
    gst = pd.read_parquet(ROOT / 'results' / '67_graphst' / 'per_sample' / f'human_{tag}.parquet',
                          columns=['barcode', 'graphst_domain'])
    gst['barcode'] = gst['barcode'] + '-' + tag
    gst = gst.set_index('barcode')
    scored[tag] = scored[tag].join(s65).join(gst)
    print(tag, 'spots:', len(scored[tag]), '| with microglia_enrichment:',
          scored[tag].microglia_enrichment.notna().sum(),
          '| with graphst_domain:', scored[tag].graphst_domain.notna().sum())

# ---------------- CA1-like domain per slice ----------------
# marker rule from manuscript: RGS14 = CA1-like, PROX1 = DG-like
ca1_domain = {}
for tag in SAMPLES:
    ad = ads[tag]
    df = scored[tag]
    expr = pd.DataFrame(index=df.index)
    for gene in ['RGS14', 'PROX1']:
        if gene in ad.var_names:
            v = ad[:, gene].X
            v = v.toarray().ravel() if sparse.issparse(v) else np.asarray(v).ravel()
            expr[gene] = v
        else:
            expr[gene] = np.nan
            print(f'WARNING: {gene} not in {tag} var_names')
    expr['z_RGS14'] = (expr.RGS14 - expr.RGS14.mean()) / expr.RGS14.std()
    expr['z_PROX1'] = (expr.PROX1 - expr.PROX1.mean()) / expr.PROX1.std()
    expr['domain'] = df.graphst_domain.values
    dom_stats = expr.groupby('domain')[['z_RGS14', 'z_PROX1']].mean()
    print(f'\n{tag} per-domain marker z-means:\n{dom_stats.round(3)}')
    ca1_domain[tag] = dom_stats.z_RGS14.idxmax()
    print(f'{tag} CA1-like domain = {ca1_domain[tag]}')

# ---------------- effect sizes ----------------
SCORES = ['score_LDAM_full', 'score_FER_full', 'score_FER_pro', 'score_FER_anti', 'score_FER_net']
layers = {}
for tag in SAMPLES:
    df = scored[tag]
    thr = df.microglia_enrichment.quantile(0.75)
    layers[tag] = {
        'all_spots': df,
        'microglia_topQ': df[df.microglia_enrichment >= thr],
        'CA1_like_domain': df[df.graphst_domain.astype(str) == str(ca1_domain[tag])],
    }
    print(tag, {k: len(v) for k, v in layers[tag].items()})

rows = []
for layer in ['all_spots', 'microglia_topQ', 'CA1_like_domain']:
    for s in SCORES + ['microglia_enrichment']:
        hs = layers['HS'][layer][s].dropna()
        ct = layers['CTRL'][layer][s].dropna()
        rbc = rank_biserial(hs, ct)
        rows.append({'layer': layer, 'score': s, 'rbc_HS_vs_CTRL': rbc,
                     'n_HS': len(hs), 'n_CTRL': len(ct),
                     'median_HS': hs.median(), 'median_CTRL': ct.median()})
eff = pd.DataFrame(rows)
eff.to_csv(OUT / 'm2_effect_sizes.tsv', sep='\t', index=False)
print('\n== HS vs CTRL rank-biserial ==')
print(eff.pivot(index='score', columns='layer', values='rbc_HS_vs_CTRL').round(3).to_string())

# ---------------- within-slice co-localization ----------------
rows = []
for tag in SAMPLES:
    df = scored[tag]
    for s in ['score_FER_full', 'score_FER_pro', 'score_FER_anti', 'score_FER_net',
              'microglia_enrichment']:
        rho, p = stats.spearmanr(df.score_LDAM_full, df[s], nan_policy='omit')
        rows.append({'sample': tag, 'target': s, 'rho_vs_LDAM': rho, 'p': p, 'n': len(df)})
ws = pd.DataFrame(rows)
ws.to_csv(OUT / 'm2_within_slice_coloc.tsv', sep='\t', index=False)
print('\n== within-slice Spearman with LDAM ==')
print(ws.pivot(index='target', columns='sample', values='rho_vs_LDAM').round(3).to_string())

# ---------------- figure ----------------
fig = plt.figure(figsize=(11, 6.2))
gspec = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.25], hspace=0.32, wspace=0.25)
map_scores = [('score_LDAM_full', 'LDAM'), ('score_FER_pro', 'FER driver'),
              ('score_FER_anti', 'FER suppressor'), ('score_FER_net', 'FER net')]
for i, tag in enumerate(['CTRL', 'HS']):
    df = scored[tag]
    for j, (s, lab) in enumerate(map_scores):
        ax = fig.add_subplot(gspec[i, j])
        v = df[s]
        sc_plot = ax.scatter(df.array_col, -df.array_row, c=v, s=1.5, cmap='viridis',
                             vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98),
                             rasterized=True)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(lab, fontsize=9)
        if j == 0:
            ax.set_ylabel(tag, fontsize=10)
# effect-size bar panel
ax = fig.add_subplot(gspec[:, 4])
plot_rows = [('score_LDAM_full', 'LDAM', '#1f77b4'), ('score_FER_full', 'FER full', '#d62728'),
             ('score_FER_pro', 'FER driver', '#e6550d'), ('score_FER_anti', 'FER suppressor', '#2ca02c'),
             ('score_FER_net', 'FER net', '#9467bd')]
layer_marks = [('all_spots', 'o', 'all spots'), ('microglia_topQ', 's', 'microglia top-Q'),
               ('CA1_like_domain', '^', 'CA1-like domain')]
ypos = np.arange(len(plot_rows))[::-1]
for (s, lab, c), y in zip(plot_rows, ypos):
    for layer, mk, _ in layer_marks:
        r = eff[(eff.score == s) & (eff.layer == layer)]
        ax.plot(r.rbc_HS_vs_CTRL, y, marker=mk, color=c, ms=6,
                mfc='none' if layer != 'all_spots' else c, mew=1.4)
ax.axvline(0, color='#666666', lw=0.6, ls='--')
ax.set_yticks(ypos); ax.set_yticklabels([r[1] for r in plot_rows])
ax.set_xlabel('rank-biserial r (HS vs CTRL)')
ax.set_title('effect sizes by layer', fontsize=9)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker=mk, color='#666666', ls='',
                          mfc='#666666' if layer == 'all_spots' else 'none', mew=1.4, label=lab)
                   for (layer, mk, lab) in layer_marks], fontsize=7, loc='lower right', frameon=False)
fig.suptitle('M2 — human spatial (GSE288888): direction-resolved ferroptosis arms, MTLE-HS vs CTRL',
             fontsize=10)
fig.savefig(OUT / 'Fig_M2_human_spatial_arms.pdf', dpi=300)
fig.savefig(OUT / 'Fig_M2_human_spatial_arms.png', dpi=300)
print('\nSaved m2_effect_sizes.tsv, m2_within_slice_coloc.tsv, Fig_M2 pdf/png')
