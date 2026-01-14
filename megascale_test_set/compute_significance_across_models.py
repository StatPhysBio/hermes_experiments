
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
    AA_TO_SIZE_BUCKET,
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

def score_models_pairwise_significance__bucketed_by_size(model1, model2, paired_test, bucketing, pos_cutoff=0.0, **paired_test_kwargs):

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
        bucket_wt, bucket_mt = AA_TO_SIZE_BUCKET[ol_wt], AA_TO_SIZE_BUCKET[ol_mut]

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


    p_values = {}

    for model1, model2 in tqdm(model_pairs):
        model_pair_results = score_models_pairwise_significance__bucketed_by_size(model1, model2, paired_test, bucketing, pos_cutoff=pos_cutoff)

        for key in model_pair_results:
            if key not in p_values:
                p_values[key] = {}
            
            p_values[key][f'{model1} vs {model2}'] = {
                metric: model_pair_results[key][metric]['p_value']
                for metric in model_pair_results[key]
            }
    
    ## save the p-values in a json file
    os.makedirs('significance', exist_ok=True)
    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_{bucketing}.json', 'w') as f:
        json.dump(p_values, f, indent=4)
    
    return p_values


def score_models_pairwise_significance__bucketed_by_size__between_small_large_buckets(model, pos_cutoff=0.0, **test_kwargs):

    ## get the model dfs and pred columns
    df, _ = get_model_df_and_pred_column(model, pos_cutoff)

    ## merge the two dfs along [pdbid, chainid, variant]

    keys = [get_key('small', 'large'), get_key('large', 'small')]

    y_true_dict = {key: [] for key in keys}
    y_pred_dict = {key: [] for key in keys}

    for i, row in df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = AA_TO_SIZE_BUCKET[ol_wt], AA_TO_SIZE_BUCKET[ol_mut]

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

    p_values = {}

    for model in tqdm(models):
        model_results = score_models_pairwise_significance__bucketed_by_size__between_small_large_buckets(model, pos_cutoff=pos_cutoff)

        p_values[model] = {
            metric: model_results[metric]['p_value']
            for metric in model_results
        }
    
    ## save the p-values in a json file
    os.makedirs('significance', exist_ok=True)
    with open(f'significance/model_pvalues__bucketed_by_size__between_small_large_buckets.json', 'w') as f:
        json.dump(p_values, f, indent=4)
    
    return p_values


def plot_p_values_heatmap__bucketed_by_size__between_small_large_buckets(models):

    with open(f'significance/model_pvalues__bucketed_by_size__between_small_large_buckets.json', 'r') as f:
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

    ## horizontal

    plt.figure(figsize=(len(models) * 1.3, 3 * 2.0))

    ## heatmap where columns are models, rows are metrics

    p_value_matrix = np.full((3, len(models)), np.nan)
    for m_idx, metric in enumerate(['precision', 'recall', 'F1-score']):
        for model_idx, model in enumerate(models):
            p_value = p_values[model][metric + '_corrected']
            p_value_matrix[m_idx, model_idx] = p_value
    # create discrete level matrix
    levels = np.zeros_like(p_value_matrix, dtype=float)
    levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
    levels[p_value_matrix < alpha_low] = 2
    levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

    sns.heatmap(
        levels,
        xticklabels=[MODEL_TO_PRETTY_NAME[m] for m in models],
        yticklabels=['precision', 'recall', 'F1-score'],
        annot=p_value_matrix,
        fmt=".3f",
        cmap=cmap,
        norm=norm,
        cbar=False,
        annot_kws={"size": 16},
    )
    plt.xticks(rotation=60, ha='right', fontsize=16)
    plt.yticks(rotation=0, fontsize=16)
    plt.title('p-values for difference between\nsmall->large and large->small variants', fontsize=19)
    plt.tight_layout()
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets.png', dpi=300)
    plt.savefig(f'significance/pvalues__bucketed_by_size__between_small_large_buckets.pdf', dpi=300)
    plt.close()

    ## vertical

    plt.figure(figsize=(3 * 2.0, len(models) * 1.3))
    sns.heatmap(
        levels.T,
        yticklabels=[MODEL_TO_PRETTY_NAME[m] for m in models],
        xticklabels=['precision', 'recall', 'F1-score'],
        annot=p_value_matrix.T,
        fmt=".3f",
        cmap=cmap,
        norm=norm,
        cbar=False,
        annot_kws={"size": 16},
    )
    plt.yticks(rotation=0, fontsize=16)
    plt.xticks(rotation=60, ha='right', fontsize=16)
    plt.title('p-values\nsmall->large\nvs.\nlarge->small', fontsize=19)
    plt.tight_layout()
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


def do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values):
    # do multiple testing correction (Holm-Bonferroni) for each metric separately
    from statsmodels.stats.multitest import multipletests
    for key in p_values:
        for metric in ['precision', 'recall', 'F1-score']:
            pvals = [p_values[key][model_pair][metric] for model_pair in p_values[key]]
            _, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='holm')
            for i, model_pair in enumerate(p_values[key].keys()):
                p_values[key][model_pair][metric + '_corrected'] = pvals_corrected[i]
    return p_values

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
        p_values = json.load(f)
    
    p_values = do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    # Build a 3-color colormap (grey, yellow, green)
    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    keys = get_keys_for_bucketing(bucketing)

    fontsize = 19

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
            
            ax.set_title(f'{key}', fontsize=fontsize)
            ax.tick_params(axis='x', rotation=60, labelsize=fontsize-2)
            ax.tick_params(axis='y', rotation=0, labelsize=fontsize-2)

            for label in ax.get_xticklabels():
                label.set_ha('right')

        
        # adjust subplots to put the metric in there
        plt.suptitle(f'{metric}', fontsize=fontsize+3)

        plt.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_size{bucketing}_{metric}.png', dpi=300)
        plt.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_size{bucketing}_{metric}.pdf', dpi=300)
        plt.close()


def plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_in_one_figure(models, paired_test):

    with open(f'significance/pairwise_model_pvalues_{paired_test}__bucketed_by_size_reduced.json', 'r') as f:
        p_values = json.load(f)
    
    p_values = do_multiple_teasting_correction_per_metric__bucketed_by_size(p_values)

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    # Build a 3-color colormap (grey, yellow, green)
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
    
    plt.subplots_adjust(
        top=0.94,
        hspace=0.25,
        wspace=0.10
    )

    fig.canvas.draw()
    bboxes = np.array([ax.get_position().bounds for ax in axs.ravel()])
    bboxes = bboxes.reshape(nrows, ncols, 4)

    for i, title in enumerate(metrics):
        row_boxes = bboxes[i, :, :]
        y_top = np.max(row_boxes[:, 1] + row_boxes[:, 3])
        x_center = np.mean(row_boxes[:, 0] + row_boxes[:, 2] / 2)

        # safe offset: smaller for top row, so it never exceeds 1.0
        offset = 0.025
        if y_top + offset > 0.98:
            offset = 0.98 - y_top - 0.005  # keep it inside bounds

        fig.text(
            x_center, y_top + offset, title,
            ha='center', va='bottom',
            fontsize=fontsize + 9, fontweight='bold'
        )

    plt.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1.png', dpi=300)
    plt.savefig(f'significance/pairwise_pvalues_{paired_test}_bucketed_by_sizereduced_precision_recall_f1.pdf', dpi=300)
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

    # # compute the p-values and save to json
    # compute_pvalues__bucketed_by_size__between_small_large_buckets(models, pos_cutoff)

    # plot heatmap of p-values
    plot_p_values_heatmap__bucketed_by_size__between_small_large_buckets(models)

    # # compute the p-values and save to json
    # compute_pvalues(model_pairs, paired_test, pos_cutoff)

    # plot heatmap of p-values
    plot_p_values_heatmap(models, paired_test)

    # for bucketing in ['reduced', 'full']:

    #     # compute the p-values and save to json
    #     compute_pvalues__bucketed_by_size(model_pairs, paired_test, bucketing, pos_cutoff)
        
    #     # plot heatmap of p-values
    #     plot_p_values_heatmap__bucketed_by_size(models, paired_test, bucketing)

    plot_p_values_heatmap__bucketed_by_size_reduced_all_metrics_in_one_figure(models, paired_test)


