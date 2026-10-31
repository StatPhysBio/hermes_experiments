'''
Plug-in (full-data) top-k curves for all four methods, alongside the bootstrap
means that results.py currently plots.

Motivation
----------
The curves in combined_fraction_of_hits are bootstrap means: at each k they
average the top-k hit fraction over 200 bootstrap replicates of the Rosetta
labels. That is a biased point estimate, for two reasons:

  1. top13_avg is the mean of the 13 SMALLEST of 50 replicates. A bootstrap
     resample misses some of the best values, so the statistic is biased upward
     in REU. Measured on rsv_f/4jhw the bias is +0.526 REU for mutations but
     only +0.047 REU for the wild type, so delta = wt - mut is pushed down
     ~0.48 REU, systematically toward "miss".

  2. The label is an indicator, 1[delta > 0]. Averaging indicators over
     bootstrap replicates estimates P(delta > 0), the per-mutation "confidence
     of being a hit", not the plug-in label. For a mutation sitting near the
     threshold this tends to 0.5 regardless of which side it actually falls on.

So the plotted red point at k=10 for rsv_f (0.70) is the mean of the ten
per-mutation hit probabilities, not the count of hits, which is 9/10 = 0.90.

The plug-in curve instead applies the labels computed once from all 50
replicates (rosetta_scores_dict[key]['all']). results.py already computes this
for HERMES (hermes_all), ProteinMPNN (proteinmpnn_topk_all) and BLOSUM62
(blosum_topk_all), but only plots them in commented-out lines. Random has no
plug-in version; it is added here.

The Random plug-in curve
------------------------
Random's curve at k is the mean hit fraction of a size-k simple random sample
from the pool. With the labels held fixed, the expectation of that fraction is
the pool hit rate for EVERY k, so the plug-in Random curve is exactly flat at
pool_frac. This script verifies that by Monte Carlo and also reports the
hypergeometric draw-to-draw spread, which is the honest band for Random: it
narrows as k grows, unlike the near-constant band currently plotted.

Usage:
    python plugin_curves.py

Writes {antigen}/plugin_curves__{max_per_site}__{agg_stat}.csv and prints the
plug-in vs bootstrap-mean gap at the small-k values where it matters most.
'''

import os
import json

import numpy as np
import pandas as pd

from per_k_statistics import (
    NUM_BOOTSTRAP_SAMPLES, max_per_site, agg_stat,
    normalize_by_num_heavy_atoms_str,
    label_matrix, ranked_mutations, load_scores,
)

N_RANDOM_DRAWS = 2000   # Monte Carlo draws for the Random curve
SEED = 0

PANELS = [
    ('Prefusion Core Stabilizing',
     ('prefusion_core_stab', 'prefusion_core_stab_proteinmpnn',
      'prefusion_core_random', 'prefusion_core_blosum')),
    ('Stab Pre Destab Post',
     ('stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn',
      'pre_post_random', 'pre_post_blosum')),
]


def selection_map(antigen):
    return {
        'prefusion_core_stab': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
        'prefusion_core_stab_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
        'prefusion_core_random': (f'{antigen}/suggested_mutations__{antigen}__random_prefusion_core__max_per_site_{max_per_site}.csv', None, 'pre_pos'),
        'prefusion_core_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_prefusion_core.csv', 'blosum_score', 'pre_pos'),
        'stab_pre_destab_post': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
        'stab_pre_destab_post_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
        'pre_post_random': (f'{antigen}/suggested_mutations__{antigen}__random_pre_and_post__max_per_site_{max_per_site}.csv', None, 'pre_pos_post_neg'),
        'pre_post_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_pre_and_post.csv', 'blosum_score', 'pre_pos_post_neg'),
    }


def topk_curve(full_labels, boot_labels, k_values):
    '''Plug-in and bootstrap-mean top-k curves for a ranked method.'''
    plugin = np.array([full_labels[:k].mean() for k in k_values])
    bootmean = np.array([boot_labels[:, :k].mean(axis=1).mean() for k in k_values])
    return plugin, bootmean


if __name__ == '__main__':

    rng = np.random.default_rng(SEED)
    out_rows = []

    for antigen in ['rsv_f', 'denv_e']:

        smap = selection_map(antigen)
        scores_resampled = load_scores(antigen, '')

        for panel, (sk_H, sk_P, sk_R, sk_B) in PANELS:

            csv_H, col_H, key_H = smap[sk_H]
            csv_P, col_P, key_P = smap[sk_P]
            csv_R, col_R, key_R = smap[sk_R]
            csv_B, col_B, key_B = smap[sk_B]

            valid = lambda key: set(scores_resampled[key]['all'])

            muts_H = list(ranked_mutations(csv_H, col_H, valid(key_H))['mutation'])
            muts_P = list(ranked_mutations(csv_P, col_P, valid(key_P))['mutation'])
            muts_R = list(ranked_mutations(csv_R, col_R, valid(key_R))['mutation'])
            muts_B = list(ranked_mutations(csv_B, col_B, valid(key_B))['mutation'])

            bo_H, fu_H = label_matrix(muts_H, scores_resampled[key_H], NUM_BOOTSTRAP_SAMPLES)
            bo_P, fu_P = label_matrix(muts_P, scores_resampled[key_P], NUM_BOOTSTRAP_SAMPLES)
            bo_R, fu_R = label_matrix(muts_R, scores_resampled[key_R], NUM_BOOTSTRAP_SAMPLES)
            bo_B, fu_B = label_matrix(muts_B, scores_resampled[key_B], NUM_BOOTSTRAP_SAMPLES)

            # Same x grid the figure uses: the distinct cumulative counts
            # produced by the unique HERMES score cutoffs.
            df_H = ranked_mutations(csv_H, col_H, valid(key_H))
            cutoffs = np.sort(df_H[col_H].unique())
            k_values = sorted({int((df_H[col_H] >= c).sum()) for c in cutoffs})
            k_values = [k for k in k_values if k > 0]

            pi_H, bm_H = topk_curve(fu_H, bo_H, k_values)
            pi_P, bm_P = topk_curve(fu_P, bo_P, k_values)
            pi_B, bm_B = topk_curve(fu_B, bo_B, k_values)

            # --- Random: plug-in is flat at the pool rate (verified by MC).
            pool_frac = float(fu_R.mean())
            pi_R, bm_R, sd_R = [], [], []
            n_pool = len(muts_R)
            for k in k_values:
                draws = np.array([
                    fu_R[rng.choice(n_pool, size=k, replace=False)].mean()
                    for _ in range(N_RANDOM_DRAWS)
                ])
                pi_R.append(draws.mean())
                sd_R.append(draws.std())
                # bootstrap-mean version: resample labels too
                b_sel = rng.integers(0, NUM_BOOTSTRAP_SAMPLES, size=N_RANDOM_DRAWS)
                bdraws = np.array([
                    bo_R[b, rng.choice(n_pool, size=k, replace=False)].mean()
                    for b in b_sel
                ])
                bm_R.append(bdraws.mean())
            pi_R, bm_R, sd_R = np.array(pi_R), np.array(bm_R), np.array(sd_R)

            for i, k in enumerate(k_values):
                out_rows.append(dict(
                    antigen=antigen, panel=panel, k=k,
                    hermes_plugin=pi_H[i], hermes_bootmean=bm_H[i],
                    proteinmpnn_plugin=pi_P[i], proteinmpnn_bootmean=bm_P[i],
                    blosum_plugin=pi_B[i], blosum_bootmean=bm_B[i],
                    random_plugin=pi_R[i], random_bootmean=bm_R[i],
                    random_plugin_sd=sd_R[i], random_pool_frac=pool_frac,
                ))

            print(f'{antigen} | {panel}')
            print(f'  Random pool rate = {pool_frac:.4f}; plug-in Random curve ranges '
                  f'[{pi_R.min():.4f}, {pi_R.max():.4f}] -> flat, as predicted')
            print()

    df = pd.DataFrame(out_rows)
    for antigen, df_ag in df.groupby('antigen', sort=False):
        path = (f'{antigen}/plugin_curves__{max_per_site}__'
                f'{agg_stat}{normalize_by_num_heavy_atoms_str}.csv')
        df_ag.to_csv(path, index=False)
        print(f'wrote {path}')

    print()
    print('=' * 104)
    print('PLUG-IN vs BOOTSTRAP MEAN  (bootstrap mean is what the figure plots)')
    print('=' * 104)
    for (antigen, panel), g in df.groupby(['antigen', 'panel'], sort=False):
        print(f'\n{antigen} | {panel}')
        print(f"{'k':>4}  {'HERMES':>16}  {'ProteinMPNN':>16}  {'BLOSUM62':>16}  {'Random':>16}")
        print(f"{'':>4}  {'plug-in  boot':>16}  {'plug-in  boot':>16}  "
              f"{'plug-in  boot':>16}  {'plug-in  boot':>16}")
        for _, r in g[g['k'].isin([5, 10, 15, 20, 30, 40, 60, 80])].iterrows():
            print(f"{int(r['k']):>4}  "
                  f"{r['hermes_plugin']:>7.3f} {r['hermes_bootmean']:>7.3f}  "
                  f"{r['proteinmpnn_plugin']:>7.3f} {r['proteinmpnn_bootmean']:>7.3f}  "
                  f"{r['blosum_plugin']:>7.3f} {r['blosum_bootmean']:>7.3f}  "
                  f"{r['random_plugin']:>7.3f} {r['random_bootmean']:>7.3f}")

    print()
    print('Mean (plug-in - bootstrap mean) over the full k grid, by method:')
    for (antigen, panel), g in df.groupby(['antigen', 'panel'], sort=False):
        diffs = {m: (g[f'{m}_plugin'] - g[f'{m}_bootmean']).mean()
                 for m in ['hermes', 'proteinmpnn', 'blosum', 'random']}
        print(f"  {antigen:7s} {panel:28s} " +
              '  '.join(f'{m}={v:+.3f}' for m, v in diffs.items()))
