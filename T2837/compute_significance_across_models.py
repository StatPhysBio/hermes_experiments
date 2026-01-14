
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import json
from sklearn.metrics import f1_score, precision_score, recall_score


AA_TO_SIZE_BUCKET = {
    'G': 'small',
    'A': 'small',
    'S': 'small',
    'C': 'small',
    'T': 'small',
    'P': 'small',
    'D': 'small',

    'N': 'medium',
    'V': 'medium',
    'E': 'medium',
    'Q': 'medium',
    'L': 'medium',
    'I': 'medium',

    'M': 'large',
    'H': 'large',
    'K': 'large',
    'F': 'large',
    'R': 'large',
    'Y': 'large',
    'W': 'large'
}
SIZE_BUCKETS_IN_ORDER = ['small', 'medium', 'large']


def get_model_df_and_pred_column(model, neutral_ddg_cutoff, prediction_version='pos'):

    if 'hermes' in model:
        if '__relaxed' in model:
            df = pd.read_csv(f'results_{model.split("__")[1]}/{model.split("__")[0]}/T2837_ddg_experimental-{model.split("__")[0]}-use_mt_structure=1.csv')
            # pred_column = 'log_proba_mt_in_mt__minus__log_proba_wt_in_wt'
            pred_column = 'log_proba_mt_in_mt__minus__log_proba_wt_in_wt'
        else:
            df = pd.read_csv(f'results/{model}/T2837_ddg_experimental-{model}-use_mt_structure=0.csv')
            pred_column = 'log_proba_mt__minus__log_proba_wt'
    elif 'proteinmpnn' in model:
        df = pd.read_csv(f'results/{model}/T2837_ddg_experimental-num_seq_per_target=10-use_mt_structure=0.csv')
        pred_column = 'log_p_mt__minus__log_p_wt'
    elif 'stability_oracle' in model:
        df = pd.read_csv(f'results/{model}/T2837_ddg_experimental-stability_oracle-use_mt_structure=0.csv')
        pred_column = 'neg_ddg_pred'

    df = df[df[pred_column].notnull()]

    # identify neutral mutations, then toss them
    df['neutral'] = df['score'].abs() <= neutral_ddg_cutoff
    df = df[~df['neutral']]
    
    df['true_stabilizing'] = df['score'] < -neutral_ddg_cutoff

    if prediction_version == 'pos_and_rank':
        df['predicted_stabilizing'] = (df[pred_column] > 0) | (df['rank_of_mut'] <= 2)
    elif prediction_version == 'pos':
        df['predicted_stabilizing'] = df[pred_column] > 0
    else:
        raise ValueError(f'Unknown prediction_version "{prediction_version}"')

    # make barplot divided by amino-acid type
    df['aa_wt'] = df['variant'].apply(lambda x: x[0])
    df['aa_mut'] = df['variant'].apply(lambda x: x[-1])

    return df, pred_column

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

def do_multiple_teasting_correction_per_metric(p_values):
    # do multiple testing correction (Holm-Bonferroni) for each metric separately
    from statsmodels.stats.multitest import multipletests
    for metric in ['precision', 'recall', 'F1-score']:
        pvals = [p_values[model_pair][metric] for model_pair in p_values]
        _, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for i, model_pair in enumerate(p_values.keys()):
            p_values[model_pair][metric + '_corrected'] = pvals_corrected[i]
    return p_values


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
    plt.savefig(f'significance/t2837_pairwise_pvalues_{paired_test}.png', dpi=300)
    plt.savefig(f'significance/t2837_pairwise_pvalues_{paired_test}.pdf', dpi=300)
    plt.close()



def plot_p_values_heatmap__with_megascale(dataset_to_models, paired_test):

    with open(f'significance/pairwise_model_pvalues_{paired_test}.json', 'r') as f:
        t2837_p_values = json.load(f)
    t2837_p_values = do_multiple_teasting_correction_per_metric(t2837_p_values)

    with open(f'../megascale/significance/pairwise_model_pvalues_{paired_test}.json', 'r') as f:
        megascale_p_values = json.load(f)
    megascale_p_values = do_multiple_teasting_correction_per_metric(megascale_p_values)

    p_values = {
        'T2837': t2837_p_values,
        'Megascale Test Set': megascale_p_values
    }
    datasets = list(p_values.keys())

    # thresholds
    alpha_low = 0.01
    alpha_high = 0.05

    # Build a 3-color colormap (grey, yellow, green)
    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])

    from matplotlib.colors import BoundaryNorm

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    fontsize = 23
    ncols = 3
    nrows = len(datasets)
    fig, axs = plt.subplots(figsize=(7 * 1.1 * ncols, 7 * 1.55 * nrows),
                            ncols=ncols,
                            nrows=nrows,
                            sharex=False,
                            sharey=False)

    for row, dataset in enumerate(datasets):
        models = dataset_to_models[dataset]
        for col, metric in enumerate(['precision', 'recall', 'F1-score']):
            ax = axs[row, col]
            n = len(models)
            p_value_matrix = np.full((n, n), np.nan)

            # fill lower triangle
            for i, model1 in enumerate(models):
                for j, model2 in enumerate(models):
                    if i < j:
                        p_value = p_values[dataset][f'{model1} vs {model2}'][metric + '_corrected']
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
            if dataset == 'Megascale Test Set' and metric == 'F1-score':
                print(p_value_matrix)
                print(levels)
                ## problem is here!!!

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

            ax.set_title(f'{metric}', fontsize=fontsize+5)
            ax.set_xticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_col], rotation=60, ha='right', fontsize=fontsize-2)
            if col == 0:
                ax.set_yticklabels([MODEL_TO_PRETTY_NAME[m] for m in display_models_row], rotation=0, fontsize=fontsize-2)
            else:
                ax.set_yticklabels([])
    
    plt.tight_layout()
    
    plt.subplots_adjust(
        top=0.94,
        hspace=0.75,
        wspace=0.10
    )

    fig.canvas.draw()
    bboxes = np.array([ax.get_position().bounds for ax in axs.ravel()])
    bboxes = bboxes.reshape(nrows, ncols, 4)

    for i, title in enumerate(datasets):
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

    plt.savefig(f'significance/t2837_and_megascale_pairwise_pvalues_{paired_test}.png', dpi=300)
    plt.savefig(f'significance/t2837_and_megascale_pairwise_pvalues_{paired_test}.pdf', dpi=300)
    plt.close()



MODEL_TO_PRETTY_NAME = {
    'stability_oracle': 'Stability-Oracle\n(+ cDNA117k)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ cDNA117k',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00'+'\n+ cDNA117k',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50'+'\n+ cDNA117k',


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
    models = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_cdna117k_ddg_st', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st', 'stability_oracle']
    model_pairs = list(combinations(models, 2))

    # # compute the p-values and save to json
    # compute_pvalues(model_pairs, paired_test, pos_cutoff)

    # plot heatmap of p-values
    plot_p_values_heatmap(models, paired_test)


    dataset_to_models = {
        'T2837': models,
        'Megascale Test Set': ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']
    }

    plot_p_values_heatmap__with_megascale(dataset_to_models, paired_test)


