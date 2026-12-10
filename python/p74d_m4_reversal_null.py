# -*- coding: utf-8 -*-
"""
p74d — M4: valid null for the 'reversal' rescue analysis (§3.17).
Reviewer: the 85.0% / 79.8% sign-reversal rates have no valid null — the two DE
tables are pre-filtered, so 'random doubly-significant gene sets' cannot be drawn
(the doubly-significant set IS the observed set; circular).

What we do instead:
(0) Reproduce observed: mouse 346/407=85.0%, human 414/519=79.8%, rho=-0.49/-0.47.
(1) SHARED-REFERENCE Monte Carlo null. Comparisons A (disease vs ref) and B
    (rescue vs disease) share the disease-group samples. Under H0 'perturbation
    has no effect', shared-group noise induces Corr(A_hat,B_hat) = -rho_noise
    (equal groups -> 0.5). Simulate G genes; true disease effects delta drawn
    from the empirical observed disease log2FC distribution for n_de genes,
    0 elsewhere; rescue true effect 0. Noise: eA = sig*(sqrt(r)u + sqrt(1-r)e1),
    eB = sig*(-sqrt(r)u + sqrt(1-r)e2). Apply the same observed filters
    (P<0.05 via |z|>1.96, plus |log2FC|>0.55 where the source table used it).
    sig calibrated so disease-hit count ~= observed. Null distribution of the
    reversal fraction among doubly-hit genes over n_sims; empirical P.
    Sensitivity: G in {13000, 20000, 25000}, r in {0.4, 0.5, 0.6}.
(2) Reversal stratified by disease direction (up/down) + Fisher exact.
(3) Human third table TD139 vs Con shares ONLY Con with the disease comparison
    -> shared noise induces SAME-direction bias; sign concordance with disease
    is therefore a conservative supporting check.
(4) rho on doubly-hit genes reported with standard P but flagged as computed on
    a filtered subset.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8})

ROOT = Path(r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究")
OUT = ROOT / 'results' / '74_reanalysis_topreview'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261019)

F_MOUSE = ROOT / 'data' / 'JCI2023_Tau22_Lgals3KO_差异基因表.xlsx'
F_HUMAN = ROOT / 'data' / 'JCI2023_iMGL_TD139_差异基因表.xlsx'


def load(f, sheet):
    df = pd.read_excel(f, sheet_name=sheet, skiprows=1)
    df.columns = ['gene_id', 'symbol', 'ncbi', 'log2fc', 'p']
    return df.dropna(subset=['gene_id', 'log2fc', 'p'])


DS = {
    'mouse_Tau22_Lgals3KO': {
        'disease': load(F_MOUSE, '6B; TG3WT_vs_WG3WT'),
        'rescue': load(F_MOUSE, '6B; TG3KO_vs_TG3WT'),
        'fc_filter': 0.30,   # verified: min |log2fc| = 0.3001
        'obs_reversal': 346 / 407,
    },
    'human_iMGL_TD139': {
        'disease': load(F_HUMAN, '2B; pT vs Con Log2 0.55'),
        'rescue': load(F_HUMAN, '2B; pTauTD139 vs pTau Log2 0.55'),
        'fc_filter': 0.55,
        'obs_reversal': 414 / 519,
    },
}
# verify actual filtering of source tables
for name, d in DS.items():
    for k in ['disease', 'rescue']:
        t = d[k]
        print(f"{name} {k}: n={len(t)}, min|fc|={t.log2fc.abs().min():.4f}, max p={t.p.max():.5f}")

rows_obs = []
merged = {}
for name, d in DS.items():
    m = d['disease'].merge(d['rescue'], on='gene_id', suffixes=('_A', '_B'))
    rev = (np.sign(m.log2fc_A) != np.sign(m.log2fc_B)).sum()
    rho, prho = stats.spearmanr(m.log2fc_A, m.log2fc_B)
    pb = stats.binomtest(int(rev), len(m), 0.5, alternative='greater').pvalue
    merged[name] = m
    rows_obs.append({'dataset': name, 'n_double_hit': len(m), 'n_reversed': int(rev),
                     'reversal_frac': rev / len(m), 'binom_p_vs_0.5': pb,
                     'spearman_rho': rho, 'spearman_p': prho})
    print(f"\n{name}: double-hit {len(m)}, reversed {rev} ({rev/len(m):.3%}), "
          f"rho={rho:.3f} (P={prho:.2e})")
    # stratified by disease direction
    for direction, sub in m.groupby(np.sign(m.log2fc_A)):
        r = (np.sign(sub.log2fc_A) != np.sign(sub.log2fc_B)).mean()
        print(f"  disease {'up' if direction > 0 else 'down'}: n={len(sub)}, reversal={r:.3f}")
    up = m[m.log2fc_A > 0]; dn = m[m.log2fc_A < 0]
    a = (np.sign(up.log2fc_A) != np.sign(up.log2fc_B)).sum()
    b = len(up) - a
    c = (np.sign(dn.log2fc_A) != np.sign(dn.log2fc_B)).sum()
    dd = len(dn) - c
    or_, pf = stats.fisher_exact([[a, b], [c, dd]])
    print(f"  Fisher up-vs-down reversal: OR={or_:.3f}, P={pf:.3g}")

obs_df = pd.DataFrame(rows_obs)
obs_df.to_csv(OUT / 'm4_observed_reversal.tsv', sep='\t', index=False)


# ---------------- Monte Carlo shared-reference null ----------------
def simulate_null(disease_obs: pd.DataFrame, fc_filter: float,
                  G: int, r: float, n_de: int, sig: float, n_sims: int = 500,
                  same_direction: bool = False):
    """Null distribution of reversal fraction among doubly-hit genes.
    same_direction=True: second comparison shares the reference in the SAME
    direction (e.g. TD139 vs Con vs disease pTau vs Con) -> +rho noise corr,
    and the statistic is sign CONCORDANCE (conservative check)."""
    delta_pool = disease_obs.log2fc.values
    fracs = []
    for _ in range(n_sims):
        delta = np.zeros(G)
        idx = rng.choice(G, n_de, replace=False)
        delta[idx] = rng.choice(delta_pool, n_de, replace=True)
        u = rng.standard_normal(G)
        e1 = rng.standard_normal(G)
        e2 = rng.standard_normal(G)
        A = delta + sig * (np.sqrt(r) * u + np.sqrt(1 - r) * e1)
        sgn = 1.0 if same_direction else -1.0
        B = 0.0 + sig * (sgn * np.sqrt(r) * u + np.sqrt(1 - r) * e2)
        hitA = (np.abs(A) / sig > 1.96) & (np.abs(A) > fc_filter)
        hitB = (np.abs(B) / sig > 1.96) & (np.abs(B) > fc_filter)
        both = hitA & hitB
        n_both = both.sum()
        if n_both < 30:
            continue
        if same_direction:
            fracs.append(((np.sign(A[both]) == np.sign(B[both])).mean(), n_both))
        else:
            fracs.append(((np.sign(A[both]) != np.sign(B[both])).mean(), n_both))
    return pd.DataFrame(fracs, columns=['stat', 'n_double_hit'])


def calibrate_n_de(disease_obs: pd.DataFrame, target_hits: int, fc_filter: float,
                   G: int, sig: float) -> int:
    """Bisection on n_de (number of truly DE genes) with sigma fixed at
    fc_filter/1.96 so that the p<0.05 and |fc| filters are equally binding
    (validated on mouse: heuristic sigma 0.153 vs freely calibrated 0.164).
    Disease-hit count ~= target."""
    delta_pool = disease_obs.log2fc.values

    def n_hits(n_de):
        delta = np.zeros(G)
        idx = rng.choice(G, n_de, replace=False)
        delta[idx] = rng.choice(delta_pool, n_de, replace=True)
        e = rng.standard_normal(G)
        A = delta + sig * e
        return int(((np.abs(A) / sig > 1.96) & (np.abs(A) > fc_filter)).sum())

    lo, hi = target_hits, G
    for _ in range(20):
        mid = (lo + hi) // 2
        if n_hits(mid) > target_hits:
            hi = mid
        else:
            lo = mid
    return (lo + hi) // 2


null_rows = []
G_MAIN = 20000
for name, d in DS.items():
    n_hit_obs = len(d['disease'])
    sig = d['fc_filter'] / 1.96  # p<0.05 and |fc| filters equally binding
    for G in [G_MAIN]:
        n_de = calibrate_n_de(d['disease'], n_hit_obs, d['fc_filter'], G, sig)
        print(f'\n{name}: G={G}, sigma={sig:.3f}, n_de calibrated = {n_de} '
              f'(target disease hits {n_hit_obs})')
        for r in [0.4, 0.5, 0.6]:
            sim = simulate_null(d['disease'], d['fc_filter'], G, r, n_de, sig)
            obs = d['obs_reversal']
            emp_p = (1 + (sim.stat >= obs).sum()) / (1 + len(sim))
            null_rows.append({'dataset': name, 'G': G, 'rho_noise': r, 'sigma': sig,
                              'n_de': n_de,
                              'null_median_reversal': sim.stat.median(),
                              'null_q95': sim.stat.quantile(0.95),
                              'null_max': sim.stat.max(),
                              'obs_reversal': obs, 'empirical_p': emp_p,
                              'n_sims': len(sim),
                              'null_median_n_double_hit': sim.n_double_hit.median()})
            print(f"  rho_noise={r}: null median {sim.stat.median():.3f} "
                  f"[q95 {sim.stat.quantile(0.95):.3f}, max {sim.stat.max():.3f}] "
                  f"vs obs {obs:.3f} -> empirical P = {emp_p:.4f} "
                  f"(null median n_double_hit {sim.n_double_hit.median():.0f})")
            sim.to_csv(OUT / f"m4_null_dist_{name}_rho{int(r*100)}.tsv", sep='\t', index=False)

null_df = pd.DataFrame(null_rows)
null_df.to_csv(OUT / 'm4_null_summary.tsv', sep='\t', index=False)

# sensitivity over G at rho_noise = 0.5
sens_rows = []
for name, d in DS.items():
    n_hit_obs = len(d['disease'])
    sig = d['fc_filter'] / 1.96
    for G in [13000, 25000]:
        n_de = calibrate_n_de(d['disease'], n_hit_obs, d['fc_filter'], G, sig)
        sim = simulate_null(d['disease'], d['fc_filter'], G, 0.5, n_de, sig)
        obs = d['obs_reversal']
        emp_p = (1 + (sim.stat >= obs).sum()) / (1 + len(sim))
        sens_rows.append({'dataset': name, 'G': G, 'rho_noise': 0.5, 'sigma': sig,
                          'n_de': n_de,
                          'null_median_reversal': sim.stat.median(),
                          'obs_reversal': obs, 'empirical_p': emp_p})
        print(f"  sensitivity G={G}: null median {sim.stat.median():.3f}, "
              f"empirical P = {emp_p:.4f}")
pd.DataFrame(sens_rows).to_csv(OUT / 'm4_null_sensitivity_G.tsv', sep='\t', index=False)

# ---------------- human third table: TD139 vs Con (shares only Con) ----------------
third = load(F_HUMAN, 'S4L; TD139 vs Con Log2 0.55')
m3 = DS['human_iMGL_TD139']['disease'].merge(third, on='gene_id', suffixes=('_A', '_C'))
conc = (np.sign(m3.log2fc_A) == np.sign(m3.log2fc_C)).mean()
print(f"\nhuman TD139vsCon vs disease: n={len(m3)}, sign concordance = {conc:.3f} "
      f"(shared-Con noise biases SAME direction, so >50% expected under null)")
# concordance null under same-direction shared-reference noise
d = DS['human_iMGL_TD139']
sig = d['fc_filter'] / 1.96
n_de = calibrate_n_de(d['disease'], len(d['disease']), d['fc_filter'], G_MAIN, sig)
for r in [0.5]:
    simc = simulate_null(d['disease'], d['fc_filter'], G_MAIN, r, n_de, sig,
                         same_direction=True)
    emp_p = (1 + (simc.stat >= conc).sum()) / (1 + len(simc))
    print(f"  concordance null (rho=+{r}): median {simc.stat.median():.3f} "
          f"[q95 {simc.stat.quantile(0.95):.3f}] vs obs {conc:.3f} -> empirical P = {emp_p:.4f}")
    with open(OUT / 'm4_concordance_null.tsv', 'w') as fh:
        fh.write(f"obs_concordance\t{conc:.4f}\nn_double_hit\t{len(m3)}\n"
                 f"null_median\t{simc.stat.median():.4f}\nnull_q95\t{simc.stat.quantile(0.95):.4f}\n"
                 f"empirical_p\t{emp_p:.4f}\nrho_noise\t{r}\n")

# ---------------- figure: null histograms ----------------
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, name, lab in zip(axes, ['mouse_Tau22_Lgals3KO', 'human_iMGL_TD139'],
                         ['mouse Tau22 Lgals3-KO', 'human iMGL TD139']):
    colors = {0.4: '#6baed6', 0.5: '#d62728', 0.6: '#9467bd'}
    for r in [0.4, 0.5, 0.6]:
        sim = pd.read_csv(OUT / f"m4_null_dist_{name}_rho{int(r*100)}.tsv", sep='\t')
        ax.hist(sim.stat, bins=30, histtype='step', lw=1.2,
                color=colors[r], label=f'null ρ_noise={r}')
    obs = DS[name]['obs_reversal']
    ax.axvline(obs, color='black', lw=1.5, ls='-',
               label=f'observed = {obs:.3f}')
    ax.set_xlabel('reversal fraction among doubly-hit genes')
    ax.set_ylabel('simulations')
    ax.set_title(lab, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
fig.suptitle('M4 — shared-reference Monte Carlo null for sign-reversal rates (G = 20,000)', fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT / 'Fig_M4_reversal_null.pdf', dpi=300)
fig.savefig(OUT / 'Fig_M4_reversal_null.png', dpi=300)
print('\nSaved m4_observed_reversal.tsv, m4_null_summary.tsv, m4_null_sensitivity_G.tsv, Fig_M4 pdf/png')
