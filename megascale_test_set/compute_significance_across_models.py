
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import json
from sklearn.metrics import f1_score, precision_score, recall_score

from gridplot_per_mutation_comparison import (
    get_model_df_and_pred_column,
)

from size_performance_analysis import (
    AA_TO_SIZE_BUCKET_LISTS
)

def paired_bootstrap_pvalue(y_true, y_pred_A, y_pred_B,
                            metric_fn=f1_score,
                            n_boot=1000,
                            rng_seed=42,
                            alternative='two-sided',
                            stratify=None):
    """
    Paired bootstrap test for difference in metric_fn between model A and B.
    Returns observed_diff, p_value, (ci_lower, ci_upper), boot_diffs array.
    - y_true, y_pred_A, y_pred_B: 1D numpy arrays (same length)
    - metric_fn: callable(y_true_subset, y_pred_subset) -> scalar
    - alternative: 'two-sided', 'greater' (A > B), 'less' (A < B)
    - stratify: None or array of class labels to perform stratified resampling
    """
    rng = np.random.default_rng(rng_seed)
    y_true = np.asarray(y_true)
    yA = np.asarray(y_pred_A)
    yB = np.asarray(y_pred_B)
    n = len(y_true)
    if not (len(yA) == n and len(yB) == n):
        raise ValueError("All inputs must have the same length")

    # observed difference
    obs_A = metric_fn(y_true, yA)
    obs_B = metric_fn(y_true, yB)
    observed_diff = obs_A - obs_B

    boot_diffs = []
    for i in range(n_boot):
        if stratify is None:
            idx = rng.integers(0, n, size=n)
        else:
            # simple stratified: sample within each stratum
            idx = []
            stratify = np.asarray(stratify)
            for cl in np.unique(stratify):
                locs = np.where(stratify == cl)[0]
                idx_cl = rng.choice(locs, size=len(locs), replace=True)
                idx.append(idx_cl)
            idx = np.concatenate(idx)
            # if you want random order:
            rng.shuffle(idx)

        y_true_b = y_true[idx]
        yA_b = yA[idx]
        yB_b = yB[idx]

        try:
            mA = metric_fn(y_true_b, yA_b)
            mB = metric_fn(y_true_b, yB_b)
            boot_diffs.append(mA - mB)
        except Exception:
            # skip bootstrap samples where metric undefined (e.g., no positives).
            continue

    boot_diffs = np.array(boot_diffs)
    # Confidence interval for difference (percentile)
    ci_lower, ci_upper = np.percentile(boot_diffs, [2.5, 97.5])

    # p-value (approximate)
    if alternative == 'two-sided':
        p_value = np.mean(np.abs(boot_diffs) >= np.abs(observed_diff))
    elif alternative == 'greater':  # H1: A > B
        p_value = np.mean(boot_diffs <= 0)
    elif alternative == 'less':     # H1: A < B
        p_value = np.mean(boot_diffs >= 0)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    return observed_diff, p_value, (ci_lower, ci_upper), boot_diffs


def paired_permutation_test(y_true, y_pred_A, y_pred_B, metric_fn,
                            n_perm=1000,
                            rng_seed=42,
                            alternative='two-sided'):
    rng = np.random.default_rng(rng_seed)
    y_true = np.asarray(y_true)
    yA = np.asarray(y_pred_A)
    yB = np.asarray(y_pred_B)
    n = len(y_true)

    obs_diff = metric_fn(y_true, yA) - metric_fn(y_true, yB)

    perm_diffs = []
    for _ in range(n_perm):
        # decide for each sample whether to swap A and B (50% chance)
        swap_mask = rng.random(n) < 0.5
        permA = np.where(swap_mask, yB, yA)
        permB = np.where(swap_mask, yA, yB)

        try:
            mA = metric_fn(y_true, permA)
            mB = metric_fn(y_true, permB)
            perm_diffs.append(mA - mB)
        except Exception:
            # skip if metric undefined; alternatively handle explicitly
            continue

    perm_diffs = np.array(perm_diffs)
    if alternative == 'two-sided':
        p_value = np.mean(np.abs(perm_diffs) >= np.abs(obs_diff))
    elif alternative == 'greater':
        p_value = np.mean(perm_diffs >= obs_diff)  # probability under null of >= observed
    elif alternative == 'less':
        p_value = np.mean(perm_diffs <= obs_diff)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    return obs_diff, p_value, perm_diffs


def bootstrap_p_value_different_datasets(y_true_1, y_pred_1, y_true_2, y_pred_2, metric_fn, n_boot=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    n1, n2 = len(y_true_1), len(y_true_2)

    # observed difference
    m1 = metric_fn(y_true_1, y_pred_1)
    m2 = metric_fn(y_true_2, y_pred_2)
    delta_obs = m1 - m2

    # bootstrap sampling
    deltas = []
    for _ in range(n_boot):
        idx1 = rng.integers(0, n1, n1)
        idx2 = rng.integers(0, n2, n2)
        m1b = metric_fn(y_true_1[idx1], y_pred_1[idx1])
        m2b = metric_fn(y_true_2[idx2], y_pred_2[idx2])
        deltas.append(m1b - m2b)

    deltas = np.array(deltas)
    p_value = 2 * min(
        np.mean(deltas >= 0),
        np.mean(deltas <= 0)
    )
    return p_value, delta_obs


def get_key(b1, b2):
    return rf'{b1} $\to$ {b2}'

def get_keys_for_bucketing(bucketing):
    if bucketing == 'reduced':
        return [get_key('small', 'large'), 'similar sizes', get_key('large', 'small')]
    elif bucketing == 'full':
        return [
            get_key('small', 'small'),
            get_key('small', 'medium'),
            get_key('small', 'large'),
            get_key('medium', 'small'),
            get_key('medium', 'medium'),
            get_key('medium', 'large'),
            get_key('large', 'small'),
            get_key('large', 'medium'),
            get_key('large', 'large'),
        ]
    else:
        raise ValueError("bucketing must be 'reduced' or 'full'")

def score_models_pairwise_significance__bucketed_by_size(model1, model2, paired_test, bucketing, aa_to_size_bucket=None, pos_cutoff=0.0, **paired_test_kwargs):

    if aa_to_size_bucket is None:
        aa_to_size_bucket = next(iter(AA_TO_SIZE_BUCKET_LISTS.values()))

    ## get the model dfs and pred columns
    df1, _ = get_model_df_and_pred_column(model1, pos_cutoff)
    df2, _ = get_model_df_and_pred_column(model2, pos_cutoff)

    ## merge the two dfs along [pdbid, chainid, variant]
    merged_df = pd.merge(
        df1[['pdbid', 'chainid', 'variant', 'true_stabilizing', 'predicted_stabilizing', 'aa_wt', 'aa_mut']],
        df2[['pdbid', 'chainid', 'variant', 'true_stabilizing', 'predicted_stabilizing', 'aa_wt', 'aa_mut']],
        on=['pdbid', 'chainid', 'variant', 'aa_wt', 'aa_mut', 'true_stabilizing'],
        suffixes=('_' + model1, '_' + model2)
    )

    keys = get_keys_for_bucketing(bucketing)

    y_true_dict = {key: [] for key in keys}
    y_pred_1_dict = {key: [] for key in keys}
    y_pred_2_dict = {key: [] for key in keys}

    for i, row in merged_df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = aa_to_size_bucket[ol_wt], aa_to_size_bucket[ol_mut]

        if bucketing == 'reduced':
            if bucket_wt == bucket_mt:
                key = 'similar sizes'
            elif bucket_wt == 'medium' or bucket_mt == 'medium':
                continue
            else:
                key = get_key(bucket_wt, bucket_mt)
        elif bucketing == 'full':
            key = get_key(bucket_wt, bucket_mt)
        else:
            raise ValueError("bucketing must be 'reduced' or 'full'")

        y_true_dict[key].append(row['true_stabilizing'])
        y_pred_1_dict[key].append(row['predicted_stabilizing_' + model1])
        y_pred_2_dict[key].append(row['predicted_stabilizing_' + model2])
    
    results = {}
    for key in keys:
        y_true = np.array(y_true_dict[key])
        y_pred_1 = np.array(y_pred_1_dict[key])
        y_pred_2 = np.array(y_pred_2_dict[key])

        for metric_name, metric_fn in [('precision', precision_score),
                                       ('recall', recall_score),
                                       ('F1-score', f1_score)]:
            if paired_test == 'permutation':
                _, p_value, _ = paired_permutation_test(
                    y_true, y_pred_1, y_pred_2,
                    metric_fn,
                    **paired_test_kwargs
                )
            elif paired_test == 'bootstrap':
                _, p_value, _, _ = paired_bootstrap_pvalue(
                    y_true, y_pred_1, y_pred_2,
                    metric_fn,
                    stratify=y_true,
                    **paired_test_kwargs
                )
            else:
                raise ValueError("paired_test must be 'permutation' or 'bootstrap'")

            if key not in results:
                results[key] = {}
            
            results[key][metric_name] = {
                'p_value': p_value,
            }
    
    return results

def score_models_pairwise_significance(model1, model2, paired_test, pos_cutoff=0.0, **paired_test_kwargs):

    ## get the model dfs and pred columns
    df1, _ = get_model_df_and_pred_column(model1, pos_cutoff)
    df2, _ = get_model_df_and_pred_column(model2, pos_cutoff)

    ## merge the two dfs along [pdbid, chainid, variant]
    merged_df = pd.merge(
        df1[['pdbid', 'chainid', 'variant', 'true_stabilizing', 'predicted_stabilizing']],
        df2[['pdbid', 'chainid', 'variant', 'true_stabilizing', 'predicted_stabilizing']],
        on=['pdbid', 'chainid', 'variant', 'true_stabilizing'],
        suffixes=('_' + model1, '_' + model2)
    )

    y_true = merged_df['true_stabilizing'].values
    y_pred_1 = merged_df['predicted_stabilizing_' + model1].values
    y_pred_2 = merged_df['predicted_stabilizing_' + model2].values
    results = {}
    for metric_name, metric_fn in [('precision', precision_score),
                                   ('recall', recall_score),
                                   ('F1-score', f1_score)]:
        if paired_test == 'permutation':
            _, p_value, _ = paired_permutation_test(
                y_true, y_pred_1, y_pred_2,
                metric_fn,
                **paired_test_kwargs
            )
        elif paired_test == 'bootstrap':
            _, p_value, _, _ = paired_bootstrap_pvalue(
                y_true, y_pred_1, y_pred_2,
                metric_fn,
                stratify=y_true,
                **paired_test_kwargs
            )
        else:
            raise ValueError("paired_test must be 'permutation' or 'bootstrap'")

        results[metric_name] = {
            'p_value': p_value,
        }
    
    return results


def compute_pvalues__bucketed_by_size(model_pairs, paired_test, bucketing, pos_cutoff):
    # p_values structure: {split_id: {key: {model_pair: {metric: p_value}}}}
    p_values = {}

    for split_id, aa_to_size_bucket in AA_TO_SIZE_BUCKET_LISTS.items():
        p_values[split_id] = {}
        for model1, model2 in tqdm(model_pairs, desc=split_id):
            model_pair_results = score_models_pairwise_significance__bucketed_by_size(
                model1, model2, paired_test, bucketing, aa_to_size_bucket, pos_cutoff=pos_cutoff
            )
            for key in model_pair_results:
                if key not in p_values[split_id]:
                    p_values[split_id][key] = {}
                p_values[split_id][key][f'{model1} vs {model2}'] = {
                    metric: model_pair_results[key][metric]['p_value']
                    for metric in model_pair_results[key]
                }

    os.makedirs('significance', exist_ok=True)
    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_{bucketing}.json', 'w') as f:
        json.dump(p_values, f, indent=4)

    return p_values


def score_models_pairwise_significance__bucketed_by_size__between_small_large_buckets(model, aa_to_size_bucket, pos_cutoff=0.0, **test_kwargs):

    ## get the model dfs and pred columns
    df, _ = get_model_df_and_pred_column(model, pos_cutoff)

    keys = [get_key('small', 'large'), get_key('large', 'small')]

    y_true_dict = {key: [] for key in keys}
    y_pred_dict = {key: [] for key in keys}

    for i, row in df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = aa_to_size_bucket[ol_wt], aa_to_size_bucket[ol_mut]

        key = get_key(bucket_wt, bucket_mt)
        if key not in keys:
            continue

        y_true_dict[key].append(row['true_stabilizing'])
        y_pred_dict[key].append(row['predicted_stabilizing'])
    
    results = {}

    for metric_name, metric_fn in [('precision', precision_score),
                                    ('recall', recall_score),
                                    ('F1-score', f1_score)]:

        p_value, _ = bootstrap_p_value_different_datasets(
            np.array(y_true_dict[get_key('small', 'large')]),
            np.array(y_pred_dict[get_key('small', 'large')]),
            np.array(y_true_dict[get_key('large', 'small')]),
            np.array(y_pred_dict[get_key('large', 'small')]),
            metric_fn,
            **test_kwargs
        )

        
        results[metric_name] = {
            'p_value': p_value,
        }
    
    return results

def compute_pvalues__bucketed_by_size__between_small_large_buckets(models, pos_cutoff):
    # p_values structure: {split_id: {model: {metric: p_value}}}
    p_values = {}

    for split_id, aa_to_size_bucket in AA_TO_SIZE_BUCKET_LISTS.items():
        p_values[split_id] = {}
        for model in tqdm(models, desc=split_id):
            model_results = score_models_pairwise_significance__bucketed_by_size__between_small_large_buckets(
                model, aa_to_size_bucket, pos_cutoff=pos_cutoff
            )
            p_values[split_id][model] = {
                metric: model_results[metric]['p_value']
                for metric in model_results
            }

    ## save the p-values in a json file
    os.makedirs('significance', exist_ok=True)
    with open(f'significance/model_pvalues__bucketed_by_size__between_small_large_buckets.json', 'w') as f:
        json.dump(p_values, f, indent=4)

    return p_values


def do_multiple_testing_correction__between_small_large_buckets(p_values):
    """Holm-Bonferroni correction across all (split_id × model) pairs for each metric.
    Input/output: {split_id: {model: {metric: p_value, ..., metric+'_corrected': ...}}}
    """
    from statsmodels.stats.multitest import multipletests
    split_ids = list(p_values.keys())
    models_list = list(p_values[split_ids[0]].keys())
    for metric in ['precision', 'recall', 'F1-score']:
        all_pvals = []
        all_keys = []
        for split_id in split_ids:
            for model in models_list:
                all_pvals.append(p_values[split_id][model][metric])
                all_keys.append((split_id, model))
        _, pvals_corrected, _, _ = multipletests(all_pvals, alpha=0.05, method='holm')
        for i, (split_id, model) in enumerate(all_keys):
            p_values[split_id][model][metric + '_corrected'] = pvals_corrected[i]
    return p_values


def plot_p_values_heatmap__bucketed_by_size__between_small_large_buckets(models):

    with open(f'significance/model_pvalues__bucketed_by_size__between_small_large_buckets.json', 'r') as f:
        p_values = json.load(f)

    p_values = do_multiple_testing_correction__between_small_large_buckets(p_values)

    split_ids = list(p_values.keys())
    n_splits = len(split_ids)
    metrics = ['precision', 'recall', 'F1-score']

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    # Build a 3-color colormap (grey, yellow, green)
    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    fontsize = 16

    def _build_matrices(split_id):
        p_value_matrix = np.full((len(metrics), len(models)), np.nan)
        for m_idx, metric in enumerate(metrics):
            for model_idx, model in enumerate(models):
                p_value_matrix[m_idx, model_idx] = p_values[split_id][model][metric + '_corrected']
        levels = np.zeros_like(p_value_matrix, dtype=float)
        levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
        levels[p_value_matrix < alpha_low] = 2
        levels = np.where(np.isnan(p_value_matrix), np.nan, levels)
        return p_value_matrix, levels

    ## horizontal: n_splits rows, each row = heatmap(rows=metrics, cols=models)
    fig, axs = plt.subplots(n_splits, 1,
                            figsize=(len(models) * 1.5, n_splits * len(metrics) * 1.2 + 1.0),
                            constrained_layout=True)
    if n_splits == 1:
        axs = [axs]

    for row_idx, split_id in enumerate(split_ids):
        ax = axs[row_idx]
        p_value_matrix, levels = _build_matrices(split_id)
        sns.heatmap(
            levels,
            xticklabels=[MODEL_TO_PRETTY_NAME[m] for m in models],
            yticklabels=metrics,
            annot=p_value_matrix,
            fmt=".3f",
            cmap=cmap,
            norm=norm,
            cbar=False,
            annot_kws={"size": fontsize},
            ax=ax,
        )
        # ax.set_title(split_id, fontsize=fontsize + 2)
        ax.tick_params(axis='x', rotation=60, labelsize=fontsize)
        ax.tick_params(axis='y', rotation=0, labelsize=fontsize)
        for label in ax.get_xticklabels():
            label.set_ha('right')

    fig.suptitle('p-values for difference between\nsmall→large and large→small variants', fontsize=fontsize + 6)
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets.png', dpi=300)
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets.pdf', dpi=300)
    plt.close()

    ## vertical: n_splits columns, each column = heatmap(rows=models, cols=metrics)
    fig, axs = plt.subplots(1, n_splits,
                            figsize=(n_splits * len(metrics) * 1.4, len(models) * 1.1),
                            constrained_layout=True)
    if n_splits == 1:
        axs = [axs]

    for col_idx, split_id in enumerate(split_ids):
        ax = axs[col_idx]
        p_value_matrix, levels = _build_matrices(split_id)
        yticklabels = [MODEL_TO_PRETTY_NAME[m] for m in models] if col_idx == 0 else []
        sns.heatmap(
            levels.T,
            yticklabels=yticklabels,
            xticklabels=metrics,
            annot=p_value_matrix.T,
            fmt=".3f",
            cmap=cmap,
            norm=norm,
            cbar=False,
            annot_kws={"size": fontsize},
            ax=ax,
        )
        # ax.set_title(split_id, fontsize=fontsize + 2)
        ax.tick_params(axis='y', rotation=0, labelsize=fontsize)
        ax.tick_params(axis='x', rotation=60, labelsize=fontsize)
        for label in ax.get_xticklabels():
            label.set_ha('right')

    fig.suptitle('p-values\nsmall→large vs. large→small', fontsize=fontsize + 4)
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets__vertical.png', dpi=300)
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets__vertical.pdf', dpi=300)
    plt.close()




def compute_pvalues(model_pairs, paired_test, pos_cutoff):

    p_values = {}
    for model1, model2 in tqdm(model_pairs):
        model_pair_results = score_models_pairwise_significance(model1, model2, paired_test, pos_cutoff=pos_cutoff)

        p_values[f'{model1} vs {model2}'] = {
            metric: model_pair_results[metric]['p_value']
            for metric in model_pair_results
        }
    
    ## save the p-values in a json file
    os.makedirs('significance', exist_ok=True)
    with open(f'significance/pairwise_model_pvalues_{paired_test}.json', 'w') as f:
        json.dump(p_values, f, indent=4)
    
    return p_values


def do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values_for_split):
    """Holm-Bonferroni correction for {key: {model_pair: {metric: p_value}}} (single split)."""
    from statsmodels.stats.multitest import multipletests
    for key in p_values_for_split:
        for metric in ['precision', 'recall', 'F1-score']:
            pvals = [p_values_for_split[key][model_pair][metric] for model_pair in p_values_for_split[key]]
            _, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='holm')
            for i, model_pair in enumerate(p_values_for_split[key].keys()):
                p_values_for_split[key][model_pair][metric + '_corrected'] = pvals_corrected[i]
    return p_values_for_split

def do_multiple_teasting_correction_per_metric(p_values):
    # do multiple testing correction (Holm-Bonferroni) for each metric separately
    from statsmodels.stats.multitest import multipletests
    for metric in ['precision', 'recall', 'F1-score']:
        pvals = [p_values[model__or__model_pair][metric] for model__or__model_pair in p_values]
        _, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for i, model__or__model_pair in enumerate(p_values.keys()):
            p_values[model__or__model_pair][metric + '_corrected'] = pvals_corrected[i]
    return p_values


def plot_p_values_heatmap__bucketed_by_size(models, paired_test, bucketing):

    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_{bucketing}.json', 'r') as f:
        all_p_values = json.load(f)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    keys = get_keys_for_bucketing(bucketing)
    fontsize = 19

    for split_id, p_values in all_p_values.items():
        p_values = do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values)

        for metric in ['precision', 'recall', 'F1-score']:

            ncols = 3
            nrows = len(keys) // ncols
            colsize = 1.0
            rowsize = 1.2 if nrows == 1 else 1.0
            fig, axs = plt.subplots(nrows,
                                    ncols,
                                    figsize=((len(models) * colsize) * ncols, (len(models) * rowsize) * nrows),
                                    sharex=True,
                                    sharey=True,
                                    constrained_layout=True,
                                    gridspec_kw={'hspace': 0.08, 'wspace': 0.07})
            axs = axs.flatten()

            for i, key in enumerate(keys):
                ax = axs[i]
                p_value_matrix = np.full((len(models), len(models)), np.nan)
                for m1_idx, model1 in enumerate(models):
                    for m2_idx, model2 in enumerate(models):
                        if m1_idx < m2_idx:
                            p_value = p_values[key][f'{model1} vs {model2}'][metric + '_corrected']
                            p_value_matrix[m2_idx, m1_idx] = p_value

                p_value_matrix = p_value_matrix[1:, :-1]
                display_models_row = models[1:]
                display_models_col = models[:-1]

                levels = np.zeros_like(p_value_matrix, dtype=float)
                levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
                levels[p_value_matrix < alpha_low] = 2
                levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

                sns.heatmap(
                    levels,
                    xticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_col],
                    yticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_row],
                    annot=p_value_matrix,
                    fmt=".3f",
                    cmap=cmap,
                    norm=norm,
                    cbar=False,
                    annot_kws={"size": fontsize - 3},
                    ax=ax
                )

                ax.set_title(f'{key}', fontsize=fontsize)
                ax.tick_params(axis='x', rotation=60, labelsize=fontsize-2)
                ax.tick_params(axis='y', rotation=0, labelsize=fontsize-2)

                for label in ax.get_xticklabels():
                    label.set_ha('right')

            fig.suptitle(f'{metric}', fontsize=fontsize+3)
            fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_size{bucketing}_{metric}__{split_id}.png', dpi=300)
            fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_size{bucketing}_{metric}__{split_id}.pdf', dpi=300)
            plt.close()


def plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_in_one_figure(models, paired_test):

    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_reduced.json', 'r') as f:
        all_p_values = json.load(f)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    keys = get_keys_for_bucketing('reduced')
    metrics = ['precision', 'recall', 'F1-score']
    fontsize = 22
    ncols = len(keys)
    nrows = len(metrics)
    colsize = 1.0
    rowsize = 1.0

    for split_id, p_values in all_p_values.items():
        p_values = do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values)

        fig, axs = plt.subplots(nrows,
                                ncols,
                                figsize=((len(models) * colsize) * ncols, (len(models) * rowsize) * nrows),
                                sharex=True,
                                sharey=True,
                                constrained_layout=False)

        for row, metric in enumerate(metrics):
            for col, key in enumerate(keys):
                ax = axs[row, col]
                p_value_matrix = np.full((len(models), len(models)), np.nan)
                for m1_idx, model1 in enumerate(models):
                    for m2_idx, model2 in enumerate(models):
                        if m1_idx < m2_idx:
                            p_value = p_values[key][f'{model1} vs {model2}'][metric + '_corrected']
                            p_value_matrix[m2_idx, m1_idx] = p_value

                p_value_matrix = p_value_matrix[1:, :-1]
                display_models_row = models[1:]
                display_models_col = models[:-1]

                levels = np.zeros_like(p_value_matrix, dtype=float)
                levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
                levels[p_value_matrix < alpha_low] = 2
                levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

                sns.heatmap(
                    levels,
                    xticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_col],
                    yticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_row],
                    annot=p_value_matrix,
                    fmt=".2f",
                    cmap=cmap,
                    norm=norm,
                    cbar=False,
                    annot_kws={"size": fontsize - 3},
                    ax=ax
                )

                ax.set_title(f'{key}', fontsize=fontsize+4)
                ax.tick_params(axis='x', rotation=60, labelsize=fontsize-2)
                ax.tick_params(axis='y', rotation=0, labelsize=fontsize-2)

                for label in ax.get_xticklabels():
                    label.set_ha('right')

        plt.tight_layout()
        plt.subplots_adjust(top=0.94, hspace=0.25, wspace=0.10)

        fig.canvas.draw()
        bboxes = np.array([ax.get_position().bounds for ax in axs.ravel()])
        bboxes = bboxes.reshape(nrows, ncols, 4)

        for i, title in enumerate(metrics):
            row_boxes = bboxes[i, :, :]
            y_top = np.max(row_boxes[:, 1] + row_boxes[:, 3])
            x_center = np.mean(row_boxes[:, 0] + row_boxes[:, 2] / 2)

            offset = 0.025
            if y_top + offset > 0.98:
                offset = 0.98 - y_top - 0.005

            fig.text(
                x_center, y_top + offset, title,
                ha='center', va='bottom',
                fontsize=fontsize + 9, fontweight='bold'
            )

        fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1__{split_id}.png', dpi=300)
        fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1__{split_id}.pdf', dpi=300)
        plt.close()


# Geometry of the three sub-regions each heatmap cell is split into, expressed in
# unit-cell coordinates (u to the right, v downwards from the top-left corner).
# 'top' is an upside-down triangle spanning the whole top edge, with its apex at
# depth 2/3; the vertical segment from that apex to the bottom edge splits what is
# left into two mirror-image quadrilaterals. All three regions have area exactly 1/3.
# 'text' is where the label goes: the centroid of the region for the top one, and the
# centroids of the bottom two nudged a little towards the middle of the cell so that
# labels of horizontally adjacent cells do not crowd each other.
CELL_REGION_GEOMETRY = {
    'top':   dict(poly=[(0.0, 0.0), (1.0, 0.0), (0.5, 2/3)],
                  text=(0.5, 2/9)),
    'left':  dict(poly=[(0.0, 0.0), (0.5, 2/3), (0.5, 1.0), (0.0, 1.0)],
                  text=(0.25, 0.70)),
    'right': dict(poly=[(1.0, 0.0), (0.5, 2/3), (0.5, 1.0), (1.0, 1.0)],
                  text=(0.75, 0.70)),
}
CELL_REGION_ORDER = ['top', 'left', 'right']


def _draw_split_cell(ax, row, col, levels, p_values, cmap, norm, fontsize,
                     regions=CELL_REGION_ORDER, edgecolor='white', linewidth=1.5):
    """Draw one heatmap cell of the (row, col) position, split into len(regions) regions.

    `levels` and `p_values` are dicts {region_name: value}. Assumes the axis is in
    heatmap coordinates (x in [0, ncols], y in [0, nrows] with the y-axis inverted).
    """
    from matplotlib.patches import Polygon

    for region in regions:
        level, p_value = levels[region], p_values[region]
        if level is None or np.isnan(level):
            continue

        geom = CELL_REGION_GEOMETRY[region]
        verts = [(col + u, row + v) for u, v in geom['poly']]
        ax.add_patch(Polygon(verts, closed=True,
                             facecolor=cmap(norm(level)),
                             edgecolor=edgecolor, linewidth=linewidth,
                             zorder=1))

        u, v = geom['text']
        ax.text(col + u, row + v, f'{p_value:.2f}',
                ha='center', va='center', zorder=2,
                fontsize=fontsize,
                color='white' if level == 2 else 'black')


def plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_and_splits_in_one_figure(models, paired_test):
    """Same layout as ..._all_metrics_in_one_figure, but the three splits are collapsed
    into a single figure: every cell is cut into three equal-area regions (one
    upside-down triangle on top, two mirror-image quadrilaterals below), one per split."""

    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_reduced.json', 'r') as f:
        all_p_values = json.load(f)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    split_ids = list(all_p_values.keys())
    assert len(split_ids) == len(CELL_REGION_ORDER), \
        f'expected {len(CELL_REGION_ORDER)} splits, got {split_ids}'

    # multiple-testing correction is still done independently within each split
    corrected = {split_id: do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values)
                 for split_id, p_values in all_p_values.items()}

    keys = get_keys_for_bucketing('reduced')
    metrics = ['precision', 'recall', 'F1-score']
    fontsize = 36
    annot_fontsize = 17  # kept small on purpose: three p-values have to fit in one cell
    ncols = len(keys)
    nrows = len(metrics)
    colsize = 1.8
    rowsize = 1.8

    display_models_row = models[1:]
    display_models_col = models[:-1]
    n_cells = len(models) - 1

    fig, axs = plt.subplots(nrows,
                            ncols,
                            figsize=((len(models) * colsize) * ncols, (len(models) * rowsize) * nrows),
                            sharex=True,
                            sharey=True,
                            constrained_layout=False)

    for row, metric in enumerate(metrics):
        for col, key in enumerate(keys):
            ax = axs[row, col]

            # one (n-1, n-1) matrix of p-values per split
            p_value_matrices = {}
            level_matrices = {}
            for split_id in split_ids:
                p_value_matrix = np.full((len(models), len(models)), np.nan)
                for m1_idx, model1 in enumerate(models):
                    for m2_idx, model2 in enumerate(models):
                        if m1_idx < m2_idx:
                            p_value = corrected[split_id][key][f'{model1} vs {model2}'][metric + '_corrected']
                            p_value_matrix[m2_idx, m1_idx] = p_value

                p_value_matrix = p_value_matrix[1:, :-1]

                levels = np.zeros_like(p_value_matrix, dtype=float)
                levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
                levels[p_value_matrix < alpha_low] = 2
                levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

                p_value_matrices[split_id] = p_value_matrix
                level_matrices[split_id] = levels

            for i in range(n_cells):
                for j in range(n_cells):
                    _draw_split_cell(
                        ax, i, j,
                        levels={region: level_matrices[split_id][i, j]
                                for region, split_id in zip(CELL_REGION_ORDER, split_ids)},
                        p_values={region: p_value_matrices[split_id][i, j]
                                  for region, split_id in zip(CELL_REGION_ORDER, split_ids)},
                        cmap=cmap, norm=norm, fontsize=annot_fontsize,
                    )

            ax.set_xlim(0, n_cells)
            ax.set_ylim(n_cells, 0)  # inverted, like a heatmap
            ax.set_xticks(np.arange(n_cells) + 0.5)
            ax.set_yticks(np.arange(n_cells) + 0.5)
            ax.set_xticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_col])
            ax.set_yticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_row])
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_title(f'{key}', fontsize=fontsize+7)
            ax.tick_params(axis='x', rotation=60, labelsize=fontsize-1)
            ax.tick_params(axis='y', rotation=0, labelsize=fontsize-1)

            for label in ax.get_xticklabels():
                label.set_ha('right')

    plt.tight_layout()
    plt.subplots_adjust(top=0.94, hspace=0.25, wspace=0.10)

    fig.canvas.draw()
    bboxes = np.array([ax.get_position().bounds for ax in axs.ravel()])
    bboxes = bboxes.reshape(nrows, ncols, 4)

    for i, title in enumerate(metrics):
        row_boxes = bboxes[i, :, :]
        y_top = np.max(row_boxes[:, 1] + row_boxes[:, 3])
        x_center = np.mean(row_boxes[:, 0] + row_boxes[:, 2] / 2)

        offset = 0.025
        if y_top + offset > 0.98:
            offset = 0.98 - y_top - 0.005

        fig.text(
            x_center, y_top + offset, title,
            ha='center', va='bottom',
            fontsize=fontsize + 12, fontweight='bold'
        )

    fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1__all_splits.png', dpi=300)
    fig.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1__all_splits.pdf', dpi=300)
    plt.close()


def plot_p_values_heatmap(models, paired_test):
    with open(f'significance/pairwise_model_pvalues_{paired_test}.json', 'r') as f:
        p_values = json.load(f)
    
    p_values = do_multiple_teasting_correction_per_metric(p_values)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    # Build a 3-color colormap (grey, yellow, green)
    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    fontsize = 19
    ncols = 3
    nrows = 1
    fig, axs = plt.subplots(figsize=(len(models) * 1.0 * ncols, len(models) * 1.2 * nrows), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

    for ax, metric in zip(axs, ['precision', 'recall', 'F1-score']):
        n = len(models)
        p_value_matrix = np.full((n, n), np.nan)

        # fill lower triangle
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models):
                if i < j:
                    p_value = p_values[f'{model1} vs {model2}'][metric + '_corrected']
                    p_value_matrix[j, i] = p_value

        # mask out the topmost row and rightmost column
        p_value_matrix = p_value_matrix[1:, :-1]

        # corresponding subset of model names
        display_models_row = models[1:]
        display_models_col = models[:-1]

        # create discrete level matrix
        levels = np.zeros_like(p_value_matrix, dtype=float)
        levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
        levels[p_value_matrix < alpha_low] = 2
        levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

        sns.heatmap(
            levels,
            xticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_col],
            yticklabels=[MODEL_TO_PRETTY_NAME[m] for m in display_models_row],
            annot=p_value_matrix,
            fmt=".3f",
            cmap=cmap,
            norm=norm,
            cbar=False,
            annot_kws={"size": fontsize - 3},
            ax=ax
        )

        ax.set_title(f'{metric}', fontsize=fontsize+3)
        ax.set_xticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_col], rotation=60, ha='right', fontsize=fontsize - 2)
        ax.set_yticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_row], rotation=0, fontsize=fontsize - 2)
    plt.tight_layout()
    plt.savefig(f'significance/pairwise_pvalues_{paired_test}.png', dpi=300)
    plt.savefig(f'significance/pairwise_pvalues_{paired_test}.pdf', dpi=300)
    plt.close()



SPLIT_TO_PRETTY_NAME = {
    'tertiles': 'tertiles',
    'tertiles_diff_boundary_1': 'tertiles,\nshifted\nboundary',
    'large_difference': 'large\ndifference',
}


MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN\n(+ Megascale)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00'+'\n+ Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50'+'\n+ Megascale',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50'+ '\n+ Megascale',
}



if __name__ == '__main__':

    from itertools import combinations

    pos_cutoff = 0.0
    paired_test = 'permutation'
    models = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']
    model_pairs = list(combinations(models, 2))

    # # # compute the p-values and save to json
    # compute_pvalues__bucketed_by_size__between_small_large_buckets(models, pos_cutoff)

    # plot heatmap of p-values
    plot_p_values_heatmap__bucketed_by_size__between_small_large_buckets(models)

    # # compute the p-values and save to json
    # compute_pvalues(model_pairs, paired_test, pos_cutoff)

    # # plot heatmap of p-values
    # plot_p_values_heatmap(models, paired_test)

    # compute the p-values for 'reduced' bucketing and save to json
    compute_pvalues__bucketed_by_size(model_pairs, paired_test, 'reduced', pos_cutoff)

    # plot one figure per split
    plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_in_one_figure(models, paired_test)

    # plot all splits in a single figure, with every cell split into three regions
    plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_and_splits_in_one_figure(models, paired_test)


