'''
Per-k intervals and significance tests for the "Fraction of Rosetta Hits vs.
Cumulative top-ranked mutations" curves (the combined_fraction_of_hits figure
produced by results.py).

Reviewer point addressed: the bootstrap bands in that figure are wide at small
k, so a claim of the form "x of the top k mutations are Rosetta-validated"
needs an interval or a test *at that k*.

Uncertainty decomposition
-------------------------
Three separable sources contribute at a given k:

  (A) Finite-k sampling. At k=10 the fraction is the mean of 10 binary
      outcomes, so it is coarse regardless of Rosetta noise. The figure does
      NOT show this. Quantified with an exact (Clopper-Pearson) binomial CI.

  (B) Per-mutation Rosetta noise. Each mutation's hit/miss label comes from
      thresholding an aggregate over 50 stochastic Rosetta replicates.
      Quantified by bootstrapping those replicates with the wild-type
      reference HELD FIXED.

  (C) Wild-type reference noise. The label is wt_agg - mut_agg > 0, and the
      figure's bootstrap resamples the wild type's 50 replicates too. The same
      wild-type draw enters every mutation's label, so one unlucky draw flips
      many mutations at once.

(C) dominates the band in the published figure. For rsv_f / pre_pos the global
hit rate across all 1124 scored mutations swings over 5-95% [0.036, 0.427] when
the wild type is resampled, versus [0.162, 0.186] when it is held fixed - a
~20x reduction in width. It correlates ~0.83 with the top-10 fraction.

IMPORTANT - what holding the wild type fixed is and is not for
---------------------------------------------------------------
The wild-type reference is itself estimated from 50 noisy replicates, so (C) is
GENUINE estimation uncertainty, not an artifact. For rsv_f the wild type's
bootstrap SD is 5.8 REU while the top-10 hit margins are only +2.0 to +7.9 REU,
so wild-type noise really does decide whether these mutations are hits.
Conditioning it away would understate the uncertainty of any absolute claim.

Therefore `fixedwt_*` is a DIAGNOSTIC ONLY - it attributes the band width to its
source and motivates the fix (run more wild-type replicates, since that one
structure's noise enters every label). It must not be quoted as a confidence
interval for "x of the top k are Rosetta-validated". For that claim, quote
`combined_lo/hi`, which propagates wild-type noise.

Where the wild type legitimately drops out is the PAIRED between-method
comparison: the offset shifts all four curves together (HERMES vs ProteinMPNN
bootstrap curves correlate +0.86, and their difference has SD 0.15 versus 0.29
for either curve alone), so it cancels in the difference automatically, with the
wild type still resampled. The paired bootstrap p-values below therefore use the
WT-RESAMPLED labels. Using fixed-WT labels there inflates significance - the
rsv_f k=10 HERMES-vs-ProteinMPNN p-value moves from 0.055 to 0.010 - and
`p_boot_fixedwt_*` is retained only to show that inflation.

Tests at a given k
------------------
  - vs. Random: one-sided Fisher exact (equivalently hypergeometric) test of
    the top-k hit count against the size-160 random mutation pool that the blue
    curve in the figure is drawn from, with any mutation also in the top-k
    removed so the groups are disjoint. This is the test for "the top-k are
    enriched for Rosetta hits relative to background".

  - vs. ProteinMPNN / BLOSUM62 top-k: one-sided Fisher exact on the two top-k
    sets (uses full-data labels), plus a paired bootstrap p-value that holds
    the mutation sets fixed and propagates per-mutation Rosetta noise.

Multiplicity across the k grid is handled with Holm correction within each
(antigen, panel, comparison).

Prerequisites:
    python rosetta_bootstrap_fixed_wt.py     # builds the fixed-WT labels
Usage:
    python per_k_statistics.py

Writes {antigen}/per_k_statistics__{max_per_site}__{agg_stat}.csv and prints a
summary table.
'''

import os
import json

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact


# ---------------------------------------------------------------- config

NUM_BOOTSTRAP_SAMPLES = 200
max_per_site = 3
agg_stat = 'top13_avg'
normalize_by_num_heavy_atoms_str = ''

# k values at which to report intervals and tests. Clipped to the number of
# available candidates.
K_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80]

# k that the manuscript text makes a claim about; printed separately.
K_HEADLINE = 10

ALPHA = 0.05
N_DOUBLE_BOOTSTRAP = 20000
N_RANDOM_DRAWS_PER_REPLICATE = 20  # matches OPTION B in results.py

SEED = 0


# ---------------------------------------------------------------- helpers

def clopper_pearson(x, n, alpha=ALPHA):
    '''Exact (Clopper-Pearson) binomial confidence interval for x hits out of n.'''
    lo = beta_dist.ppf(alpha / 2, x, n - x + 1) if x > 0 else 0.0
    hi = beta_dist.ppf(1 - alpha / 2, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


def holm(pvals):
    '''Holm-Bonferroni step-down adjusted p-values.'''
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def label_matrix(mutations, scores_for_key, n_boot):
    '''(n_boot, len(mutations)) matrix of bootstrap hit labels, plus the
    full-data label vector.'''
    muts = list(mutations)
    boot = np.empty((n_boot, len(muts)), dtype=np.int8)
    for b in range(n_boot):
        rep = scores_for_key[str(b)]
        boot[b] = [rep[m] for m in muts]
    full = np.array([scores_for_key['all'][m] for m in muts], dtype=np.int8)
    return boot, full


def paired_bootstrap_p(h_curve, x_curve):
    '''One-sided paired bootstrap p-value for H > X, pairing on bootstrap index.
    Conditions on the mutation sets; propagates Rosetta label noise.'''
    n_ge = int(np.sum(h_curve <= x_curve))
    return (1.0 + n_ge) / (1.0 + len(h_curve))


def ranked_mutations(csvpath, column, valid_muts):
    '''Mutations sorted best-first by `column`, restricted to those with Rosetta
    scores. `column` of None means the file has no ranking (random pool).'''
    df = pd.read_csv(csvpath)
    df = df[df['mutation'].isin(valid_muts)]
    if column is not None:
        df = df.sort_values(column, ascending=False)
    return df


def load_scores(antigen, tag):
    '''tag in {"", "__fixed_wt", "__resampled_wt"}. "" is the cached dict that
    results.py wrote (wild type resampled).'''
    path = (f'{antigen}/rosetta_scores_dict__{NUM_BOOTSTRAP_SAMPLES}_samples__'
            f'{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{tag}.json')
    if not os.path.exists(path):
        hint = ('Run results.py first.' if tag == ''
                else 'Run rosetta_bootstrap_fixed_wt.py first.')
        raise FileNotFoundError(f'{path} not found. {hint}')
    with open(path, 'r') as f:
        return json.load(f)


# ---------------------------------------------------------------- main

if __name__ == '__main__':

    rng = np.random.default_rng(SEED)
    all_rows = []

    for antigen in ['rsv_f', 'denv_e']:

        selection_key_to_csvpath = {
            'prefusion_core_stab': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
            'prefusion_core_stab_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
            'prefusion_core_random': (f'{antigen}/suggested_mutations__{antigen}__random_prefusion_core__max_per_site_{max_per_site}.csv', None, 'pre_pos'),
            'prefusion_core_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_prefusion_core.csv', 'blosum_score', 'pre_pos'),
            'stab_pre_destab_post': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
            'stab_pre_destab_post_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
            'pre_post_random': (f'{antigen}/suggested_mutations__{antigen}__random_pre_and_post__max_per_site_{max_per_site}.csv', None, 'pre_pos_post_neg'),
            'pre_post_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_pre_and_post.csv', 'blosum_score', 'pre_pos_post_neg'),
        }

        scores_fixed = load_scores(antigen, '__fixed_wt')
        scores_resampled = load_scores(antigen, '')

        for panel, (sk_hermes, sk_proteinmpnn, sk_random, sk_blosum) in [
            ('Prefusion Core Stabilizing', ('prefusion_core_stab', 'prefusion_core_stab_proteinmpnn', 'prefusion_core_random', 'prefusion_core_blosum')),
            ('Stab Pre Destab Post', ('stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn', 'pre_post_random', 'pre_post_blosum')),
        ]:

            csv_H, col_H, key_H = selection_key_to_csvpath[sk_hermes]
            csv_P, col_P, key_P = selection_key_to_csvpath[sk_proteinmpnn]
            csv_R, col_R, key_R = selection_key_to_csvpath[sk_random]
            csv_B, col_B, key_B = selection_key_to_csvpath[sk_blosum]

            # Restrict to mutations scored under BOTH label sets, so the
            # decomposition compares like with like.
            def valid(key):
                return set(scores_fixed[key]['all']) & set(scores_resampled[key]['all'])

            df_H = ranked_mutations(csv_H, col_H, valid(key_H))
            df_P = ranked_mutations(csv_P, col_P, valid(key_P))
            df_R = ranked_mutations(csv_R, col_R, valid(key_R))
            df_B = ranked_mutations(csv_B, col_B, valid(key_B))

            muts_H = list(df_H['mutation'])
            muts_P = list(df_P['mutation'])
            muts_R = list(df_R['mutation'])
            muts_B = list(df_B['mutation'])

            fx_H, full_H = label_matrix(muts_H, scores_fixed[key_H], NUM_BOOTSTRAP_SAMPLES)
            fx_P, full_P = label_matrix(muts_P, scores_fixed[key_P], NUM_BOOTSTRAP_SAMPLES)
            fx_R, full_R = label_matrix(muts_R, scores_fixed[key_R], NUM_BOOTSTRAP_SAMPLES)
            fx_B, full_B = label_matrix(muts_B, scores_fixed[key_B], NUM_BOOTSTRAP_SAMPLES)

            rs_H, _ = label_matrix(muts_H, scores_resampled[key_H], NUM_BOOTSTRAP_SAMPLES)
            rs_P, _ = label_matrix(muts_P, scores_resampled[key_P], NUM_BOOTSTRAP_SAMPLES)
            rs_R, _ = label_matrix(muts_R, scores_resampled[key_R], NUM_BOOTSTRAP_SAMPLES)
            rs_B, _ = label_matrix(muts_B, scores_resampled[key_B], NUM_BOOTSTRAP_SAMPLES)

            n_H = len(muts_H)
            k_values = [k for k in K_GRID if k <= n_H]

            rows = []
            for k in k_values:

                top_H = muts_H[:k]
                hits_H = int(full_H[:k].sum())
                frac_H = hits_H / k

                # --- (A) finite-k only: exact binomial interval
                cp_lo, cp_hi = clopper_pearson(hits_H, k)

                # --- (B) per-mutation Rosetta noise, wild type held fixed
                curve_fx = fx_H[:, :k].mean(axis=1)
                fx_mean = float(curve_fx.mean())
                fx_lo = float(np.percentile(curve_fx, 100 * ALPHA / 2))
                fx_hi = float(np.percentile(curve_fx, 100 * (1 - ALPHA / 2)))

                # --- (B)+(C) what the published figure's band shows
                curve_rs = rs_H[:, :k].mean(axis=1)
                rs_mean = float(curve_rs.mean())
                rs_lo = float(np.percentile(curve_rs, 100 * ALPHA / 2))
                rs_hi = float(np.percentile(curve_rs, 100 * (1 - ALPHA / 2)))

                # --- (A)+(B)+(C) the interval to QUOTE: double bootstrap over
                #     WT-resampled replicates x mutations. Propagates all three
                #     sources, including wild-type reference noise.
                b_idx = rng.integers(0, NUM_BOOTSTRAP_SAMPLES, size=N_DOUBLE_BOOTSTRAP)
                m_idx = rng.integers(0, k, size=(N_DOUBLE_BOOTSTRAP, k))
                comb = rs_H[b_idx[:, None], m_idx].mean(axis=1)
                comb_lo = float(np.percentile(comb, 100 * ALPHA / 2))
                comb_hi = float(np.percentile(comb, 100 * (1 - ALPHA / 2)))

                # --- (A)+(B) diagnostic only: same, with the WT held fixed.
                #     Shows how much of the width is the shared WT nuisance.
                comb_fx = fx_H[b_idx[:, None], m_idx].mean(axis=1)
                comb_fx_lo = float(np.percentile(comb_fx, 100 * ALPHA / 2))
                comb_fx_hi = float(np.percentile(comb_fx, 100 * (1 - ALPHA / 2)))

                # --- baselines at the same k
                hits_P = int(full_P[:k].sum())
                hits_B = int(full_B[:k].sum())
                curve_P_fx = fx_P[:, :k].mean(axis=1)
                curve_B_fx = fx_B[:, :k].mean(axis=1)
                curve_P_rs = rs_P[:, :k].mean(axis=1)
                curve_B_rs = rs_B[:, :k].mean(axis=1)

                # --- test vs. Random (background enrichment).
                pool_mask = np.array([m not in set(top_H) for m in muts_R])
                pool_hits = int(full_R[pool_mask].sum())
                pool_n = int(pool_mask.sum())
                _, p_fisher_random = fisher_exact(
                    [[hits_H, k - hits_H], [pool_hits, pool_n - pool_hits]],
                    alternative='greater',
                )

                # Bootstrap-aware version: size-matched random draws from the
                # pool, per WT-RESAMPLED Rosetta bootstrap replicate. The shared
                # WT offset cancels in the pairing, so it need not be fixed.
                pool_idx = np.flatnonzero(pool_mask)
                rand_curve = np.empty(NUM_BOOTSTRAP_SAMPLES)
                for b in range(NUM_BOOTSTRAP_SAMPLES):
                    rand_curve[b] = np.mean([
                        rs_R[b, rng.choice(pool_idx, size=k, replace=False)].mean()
                        for _ in range(N_RANDOM_DRAWS_PER_REPLICATE)
                    ])
                p_boot_random = paired_bootstrap_p(curve_rs, rand_curve)

                # --- tests vs. ProteinMPNN and BLOSUM62 top-k
                _, p_fisher_mpnn = fisher_exact(
                    [[hits_H, k - hits_H], [hits_P, k - hits_P]], alternative='greater'
                )
                _, p_fisher_blosum = fisher_exact(
                    [[hits_H, k - hits_H], [hits_B, k - hits_B]], alternative='greater'
                )

                rows.append(dict(
                    antigen=antigen,
                    panel=panel,
                    k=k,
                    n_candidates=n_H,
                    hermes_hits=hits_H,
                    hermes_frac=frac_H,
                    # (A) finite-k only
                    cp_lo=cp_lo, cp_hi=cp_hi,
                    # (B) per-mutation Rosetta noise, WT fixed -- DIAGNOSTIC ONLY
                    fixedwt_mean=fx_mean, fixedwt_lo=fx_lo, fixedwt_hi=fx_hi,
                    # (B)+(C) the published band
                    figure_band_mean=rs_mean, figure_band_lo=rs_lo, figure_band_hi=rs_hi,
                    # (A)+(B)+(C) the interval to quote
                    combined_lo=comb_lo, combined_hi=comb_hi,
                    # (A)+(B) WT conditioned away -- DIAGNOSTIC ONLY
                    combined_fixedwt_lo=comb_fx_lo, combined_fixedwt_hi=comb_fx_hi,
                    pool_n=pool_n, pool_hits=pool_hits, pool_frac=pool_hits / pool_n,
                    proteinmpnn_hits=hits_P, proteinmpnn_frac=hits_P / k,
                    blosum_hits=hits_B, blosum_frac=hits_B / k,
                    p_fisher_vs_random=p_fisher_random,
                    p_fisher_vs_proteinmpnn=p_fisher_mpnn,
                    p_fisher_vs_blosum=p_fisher_blosum,
                    # paired bootstrap, WT resampled -- these are the ones to quote
                    p_boot_vs_random=p_boot_random,
                    p_boot_vs_proteinmpnn=paired_bootstrap_p(curve_rs, curve_P_rs),
                    p_boot_vs_blosum=paired_bootstrap_p(curve_rs, curve_B_rs),
                    # same with WT conditioned away -- shows the inflation, do not quote
                    p_boot_fixedwt_vs_proteinmpnn=paired_bootstrap_p(curve_fx, curve_P_fx),
                    p_boot_fixedwt_vs_blosum=paired_bootstrap_p(curve_fx, curve_B_fx),
                ))

            df_panel = pd.DataFrame(rows)
            for col in ['p_fisher_vs_random', 'p_fisher_vs_proteinmpnn', 'p_fisher_vs_blosum',
                        'p_boot_vs_random', 'p_boot_vs_proteinmpnn', 'p_boot_vs_blosum']:
                df_panel[col + '_holm'] = holm(df_panel[col].values)

            all_rows.append(df_panel)

    df_out = pd.concat(all_rows, ignore_index=True)

    for antigen, df_ag in df_out.groupby('antigen', sort=False):
        outpath = (f'{antigen}/per_k_statistics__{max_per_site}__'
                   f'{agg_stat}{normalize_by_num_heavy_atoms_str}.csv')
        df_ag.to_csv(outpath, index=False)
        print(f'wrote {outpath}')

    # ------------------------------------------------------------ printout

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 100)

    print()
    print('=' * 100)
    print(f'HEADLINE: intervals and tests at k = {K_HEADLINE}')
    print('=' * 100)
    for _, r in df_out[df_out['k'] == K_HEADLINE].iterrows():
        print()
        print(f"{r['antigen']}  |  {r['panel']}")
        print(f"  HERMES top-{K_HEADLINE}: {r['hermes_hits']}/{K_HEADLINE} Rosetta hits "
              f"({r['hermes_frac']:.2f}) | background {r['pool_frac']:.3f} "
              f"({r['pool_hits']}/{r['pool_n']})")
        print(f"    95% CI (A+B+C) QUOTE THIS                 : [{r['combined_lo']:.2f}, {r['combined_hi']:.2f}]")
        print(f"      decomposition:")
        print(f"        (A) finite-k only, Clopper-Pearson    : [{r['cp_lo']:.2f}, {r['cp_hi']:.2f}]")
        print(f"        (B) Rosetta noise, WT fixed  [diag]   : [{r['fixedwt_lo']:.2f}, {r['fixedwt_hi']:.2f}]"
              f"  (mean {r['fixedwt_mean']:.2f})")
        print(f"        (A+B) WT conditioned away    [diag]   : [{r['combined_fixedwt_lo']:.2f}, {r['combined_fixedwt_hi']:.2f}]")
        print(f"        (B+C) the published figure band       : [{r['figure_band_lo']:.2f}, {r['figure_band_hi']:.2f}]"
              f"  (mean {r['figure_band_mean']:.2f})")
        print(f"  vs Random      : Fisher p={r['p_fisher_vs_random']:.2e} "
              f"(Holm {r['p_fisher_vs_random_holm']:.2e}) | paired-boot p={r['p_boot_vs_random']:.3f}")
        print(f"  vs ProteinMPNN : Fisher p={r['p_fisher_vs_proteinmpnn']:.3f} "
              f"(Holm {r['p_fisher_vs_proteinmpnn_holm']:.3f}) | paired-boot p={r['p_boot_vs_proteinmpnn']:.3f} "
              f"(WT-fixed would give {r['p_boot_fixedwt_vs_proteinmpnn']:.3f}) "
              f"({r['proteinmpnn_hits']}/{K_HEADLINE})")
        print(f"  vs BLOSUM62    : Fisher p={r['p_fisher_vs_blosum']:.3f} "
              f"(Holm {r['p_fisher_vs_blosum_holm']:.3f}) | paired-boot p={r['p_boot_vs_blosum']:.3f} "
              f"(WT-fixed would give {r['p_boot_fixedwt_vs_blosum']:.3f}) "
              f"({r['blosum_hits']}/{K_HEADLINE})")

    print()
    print('=' * 100)
    print('FULL k GRID')
    print('=' * 100)
    show = ['antigen', 'panel', 'k', 'hermes_hits', 'hermes_frac',
            'cp_lo', 'cp_hi', 'combined_lo', 'combined_hi',
            'figure_band_lo', 'figure_band_hi', 'pool_frac',
            'p_fisher_vs_random', 'p_fisher_vs_random_holm',
            'p_fisher_vs_proteinmpnn', 'p_fisher_vs_proteinmpnn_holm',
            'p_fisher_vs_blosum', 'p_fisher_vs_blosum_holm']
    print(df_out[show].to_string(index=False, float_format=lambda v: f'{v:.3g}'))
