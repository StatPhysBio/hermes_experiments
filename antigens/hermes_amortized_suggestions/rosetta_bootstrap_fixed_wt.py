'''
Builds Rosetta hit/miss bootstrap labels with the wild-type reference HELD FIXED.

Why this exists
---------------
In parse_rosetta_scores() (results.py) each bootstrap replicate resamples the 50
Rosetta replicates of *every* mutation, including the wild type, and then labels
a mutation a hit via

    rosetta_delta_reu = wt_agg_stat(bootstrap) - mut_agg_stat(bootstrap) > 0

Because the same bootstrapped wild-type value enters every mutation's label, a
replicate that happens to draw a favourable wild type turns nearly all mutations
into misses at once. This shared nuisance dominates the bootstrap band: across
replicates the *global* hit rate over all scored mutations swings from ~0.04 to
~0.42, and it correlates ~0.83 with the top-10 fraction. That is most of the
band width the reviewer is asking about, and it is common to all four curves in
the figure, so it largely cancels in HERMES-vs-baseline comparisons.

This module recomputes the same bootstrap with the wild-type reference pinned to
its full-data value, isolating the per-mutation Rosetta noise. Comparing the two
decomposes the band into "where the wild-type threshold landed" versus "how
noisy each mutation's own score is".

The bootstrap itself is reimplemented in numpy (resample the 50 replicates of
each mutation independently, with replacement) rather than with
pandas.groupby().sample(), so it runs in seconds. It is statistically equivalent
but will not reproduce the cached JSON replicate-for-replicate.

Output JSON matches the schema of rosetta_scores_dict__*.json, so downstream
code can load it the same way.

Usage:
    python rosetta_bootstrap_fixed_wt.py
'''

import os
import json

import numpy as np
import pandas as pd


NUM_BOOTSTRAP_SAMPLES = 200
max_per_site = 3
agg_stat = 'top13_avg'
SEED = 0

AGG_STAT_TO_NSMALLEST = {
    'overall_avg': None,
    'top5_avg': 5,
    'top10_avg': 10,
    'top13_avg': 13,
    'top15_avg': 15,
    'top20_avg': 20,
}

ANTIGEN_TO_SPEC = {
    'rsv_f':  dict(wt_mut='S55S', pdbids=['4jhw', '3rrr']),
    'denv_e': dict(wt_mut='T55T', pdbids=['1oan', '1ok8']),
}


def load_raw_matrix(pdbid, n_replicates=50):
    '''Assemble the raw Rosetta replicate table exactly as parse_rosetta_scores
    does, and return (mutations, X) where X is (n_mutations, n_replicates).'''

    df_raw = pd.read_csv(f'rosetta_analysis/prospective_analysis/{pdbid}_raw_data_50_replicates.csv')

    df_blosum = pd.read_csv(f'rosetta_analysis/prospective_analysis/blosum_50_replicates_prospective/{pdbid}_raw_data.csv')
    df_blosum = df_blosum[~df_blosum['base_name'].isin(df_raw['base_name'])]
    df_raw = pd.concat([df_raw, df_blosum])

    df_mpnn = pd.read_csv(f'rosetta_analysis/proteinmpnn_rosetta/{pdbid}_raw_data_proteinMPNN.csv')
    df_mpnn = df_mpnn[~df_mpnn['base_name'].isin(df_raw['base_name'])]
    df_raw = pd.concat([df_raw, df_mpnn])

    counts = df_raw.groupby('base_name').size()
    bad_base_names = counts[counts != n_replicates].index.tolist()
    if bad_base_names:
        print(f'  [{pdbid}] dropping {len(bad_base_names)} base_name(s) without exactly {n_replicates} rows')
    df_raw = df_raw[~df_raw['base_name'].isin(bad_base_names)]

    df_raw = df_raw.copy()
    df_raw['mutation'] = df_raw['base_name'].apply(lambda x: x.split('_')[-1])

    # One mutation can map to several base_names; keep the grouping by mutation
    # the same as the original (groupby('mutation')), so a mutation with two
    # base_names simply has 2 * n_replicates values.
    grouped = df_raw.groupby('mutation')['Rosetta_REU']
    mutations = list(grouped.groups.keys())
    sizes = grouped.size()
    n_per_mut = int(sizes.iloc[0])
    if not (sizes == n_per_mut).all():
        # Ragged groups: fall back to a padded representation handled per-row.
        raise ValueError(
            f'[{pdbid}] mutations have differing numbers of replicates: '
            f'{sizes.value_counts().to_dict()}'
        )

    X = np.stack([grouped.get_group(m).values for m in mutations])
    return mutations, X


def agg(X, agg_stat):
    '''Aggregate statistic over axis 1 (replicates), matching compute_rosetta_stat.'''
    n = AGG_STAT_TO_NSMALLEST[agg_stat]
    if n is None:
        return X.mean(axis=1)
    return np.sort(X, axis=1)[:, :n].mean(axis=1)


def bootstrap_labels(mutations, X, wt_mut, sign, n_boot, agg_stat, fix_wt, rng):
    '''Returns (boot, full): boot is (n_boot, n_mutations) int8 hit labels, full
    is the full-data label vector.

    sign = +1 labels a hit when wt - mut > 0 (prefusion, stabilizing)
    sign = -1 labels a hit when wt - mut < 0 (postfusion, destabilizing)
    '''
    wt_i = mutations.index(wt_mut)
    n_mut, n_rep = X.shape

    full_stat = agg(X, agg_stat)
    full_delta = full_stat[wt_i] - full_stat
    full = ((full_delta > 0) if sign > 0 else (full_delta < 0)).astype(np.int8)

    boot = np.empty((n_boot, n_mut), dtype=np.int8)
    for b in range(n_boot):
        idx = rng.integers(0, n_rep, size=(n_mut, n_rep))
        Xb = np.take_along_axis(X, idx, axis=1)
        stat_b = agg(Xb, agg_stat)
        wt_val = full_stat[wt_i] if fix_wt else stat_b[wt_i]
        delta_b = wt_val - stat_b
        boot[b] = ((delta_b > 0) if sign > 0 else (delta_b < 0)).astype(np.int8)

    return boot, full


def build(antigen, agg_stat, n_boot, fix_wt, seed=SEED):
    '''Returns a dict with the same schema as rosetta_scores_dict__*.json.'''

    spec = ANTIGEN_TO_SPEC[antigen]
    rng = np.random.default_rng(seed)

    out = {}
    per_key = {}

    for key, pdbid, sign in zip(['pre_pos', 'post_neg'], spec['pdbids'], [+1, -1]):
        print(f'  {antigen} / {key} ({pdbid})')
        mutations, X = load_raw_matrix(pdbid)
        boot, full = bootstrap_labels(
            mutations, X, spec['wt_mut'], sign, n_boot, agg_stat, fix_wt, rng
        )
        per_key[key] = (mutations, boot, full)
        out[key] = {str(b): dict(zip(mutations, boot[b].tolist())) for b in range(n_boot)}
        out[key]['all'] = dict(zip(mutations, full.tolist()))

    shared = sorted(set(per_key['pre_pos'][0]) & set(per_key['post_neg'][0]))
    i_pre = [per_key['pre_pos'][0].index(m) for m in shared]
    i_post = [per_key['post_neg'][0].index(m) for m in shared]

    pre_boot, pre_full = per_key['pre_pos'][1], per_key['pre_pos'][2]
    post_boot, post_full = per_key['post_neg'][1], per_key['post_neg'][2]

    both_boot = (pre_boot[:, i_pre] & post_boot[:, i_post])
    both_full = (pre_full[i_pre] & post_full[i_post])

    out['pre_pos_post_neg'] = {
        str(b): dict(zip(shared, both_boot[b].tolist())) for b in range(n_boot)
    }
    out['pre_pos_post_neg']['all'] = dict(zip(shared, both_full.tolist()))

    return out


if __name__ == '__main__':

    for antigen in ['rsv_f', 'denv_e']:
        for fix_wt in [True, False]:
            tag = 'fixed_wt' if fix_wt else 'resampled_wt'
            print(f'{antigen}  [{tag}]')
            d = build(antigen, agg_stat, NUM_BOOTSTRAP_SAMPLES, fix_wt)

            outpath = (f'{antigen}/rosetta_scores_dict__{NUM_BOOTSTRAP_SAMPLES}_samples__'
                       f'{max_per_site}__{agg_stat}__{tag}.json')
            with open(outpath, 'w') as f:
                json.dump(d, f)
            print(f'  wrote {outpath}')

            for key in ['pre_pos', 'post_neg', 'pre_pos_post_neg']:
                full_rate = np.mean(list(d[key]['all'].values()))
                rates = np.array([
                    np.mean(list(d[key][str(b)].values())) for b in range(NUM_BOOTSTRAP_SAMPLES)
                ])
                print(f'    {key:18s} global hit rate: full-data {full_rate:.3f} | '
                      f'bootstrap mean {rates.mean():.3f}, '
                      f'5-95% [{np.percentile(rates, 5):.3f}, {np.percentile(rates, 95):.3f}]')
            print()
