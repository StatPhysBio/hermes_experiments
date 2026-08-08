
import os
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, f1_score

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'


def compute_metric(true, pred, metric):
    true = np.asarray(true)
    pred = np.asarray(pred)
    try:
        if metric == 'pearsonr':
            return pearsonr(true, pred)[0]
        elif metric == 'spearmanr':
            return spearmanr(true, pred).correlation
        elif metric == 'auroc':
            labels = (true > 0).astype(int)
            if labels.min() == labels.max():  # only one class present
                return np.nan
            return roc_auc_score(labels, pred)
        elif metric == 'f1':
            labels = (true > 0).astype(int)
            if labels.min() == labels.max():  # only one class present
                return np.nan
            pred_labels = (pred > 0).astype(int)  # positive when pred score > 0
            return f1_score(labels, pred_labels, zero_division=0)
    except Exception:
        return np.nan


METRIC_TO_PRETTY_NAME = {
    'pearsonr': 'Pearson r',
    'spearmanr': 'Spearman r',
    'auroc': 'AUROC',
    'f1': 'F1 score',
}


PDBIDS = ['1TUC', '2BTH', '2LQK', '4C26', '6EWU']
NUM_MUTS = 100


color_list = plt.get_cmap('tab20').colors

blue = color_list[0]
blue_light = color_list[1]
orange = color_list[2]
orange_light = color_list[3]
green = color_list[4]
green_light = color_list[5]
red = color_list[6]
red_light = color_list[7]
purple = color_list[8]
purple_light = color_list[9]
brown = color_list[10]
brown_light = color_list[11]
pink = color_list[12]
pink_light = color_list[13]
gray = color_list[14]
gray_light = color_list[15]
olive = color_list[16]
olive_light = color_list[17]
cyan = color_list[18]
cyan_light = color_list[19]

MODEL_TO_COLOR = {
    'stability_oracle': brown,
    'thermompnn': brown,

    'proteinmpnn_v_48_002': gray_light,
    'proteinmpnn_v_48_030': gray,

    'hermes_py_000': blue_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': red_light,
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': pink_light,
    'hermes_py_000_ft_cdna117k_ddg_st': purple_light,
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': olive_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': green_light,
    'hermes_py_000_ft_mega_thermompnn_ddg_st': cyan_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange_light,

    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': pink,
    'hermes_py_050_ft_cdna117k_ddg_st': purple,
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': olive,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': green,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange,

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,
}

MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN (+ Megascale)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50 + Megascale',
}


def open_json(model, model_idx):
    with open(f'results_single_models/{model}/test_targets-{model}-use_mt_structure=0-model_idx={model_idx}_correlations.json', 'r') as f:
        return json.load(f)

def open_csv(model, model_idx):
    return pd.read_csv(f'results_single_models/{model}/test_targets-{model}-use_mt_structure=0-model_idx={model_idx}.csv')


if __name__ == '__main__':

    models = ['hermes_py_000', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

    true_col = 'score'
    pred_col = 'log_proba_mt__minus__log_proba_wt'

    all_true_and_pred = {}
    pdbid_to_mut_idxs = {}

    for model in models:

        all_true_and_pred[model] = {}

        for model_idx in range(10):

            all_true_and_pred[model][model_idx] = {}

            curr_results_df = open_csv(model, model_idx)

            all_true_and_pred[model][model_idx]['overall'] = {
                'true': -curr_results_df[true_col].values,
                'pred': curr_results_df[pred_col].values
            }

            for pdbid in PDBIDS:

                # pdbid-specific predictions
                pdbid_df = curr_results_df.loc[curr_results_df['pdbid'] == pdbid]

                all_true_and_pred[model][model_idx][pdbid] = {
                    'true': -pdbid_df[true_col].values,
                    'pred': pdbid_df[pred_col].values
                }

                # pick the mutations only once, assume all csv files have parallel rows
                if pdbid not in pdbid_to_mut_idxs:
                    assert NUM_MUTS < len(pdbid_df)
                    pdbid_to_mut_idxs[pdbid] = np.random.choice(len(pdbid_df), size=NUM_MUTS, replace=False)

                pdbid_subset_df = pdbid_df.iloc[pdbid_to_mut_idxs[pdbid]]

                all_true_and_pred[model][model_idx][pdbid + f' subset of {NUM_MUTS}'] = {
                    'true': -pdbid_subset_df[true_col].values,
                    'pred': pdbid_subset_df[pred_col].values
                }


    ## make plot!

    xticks = [pdbid + f' subset of {NUM_MUTS}' for pdbid in PDBIDS] + [pdbid for pdbid in PDBIDS] + ['overall']

    metrics = ['pearsonr', 'spearmanr', 'auroc'] # 'f1'

    n_models = len(models)
    n_groups = len(xticks)
    group_width = 0.8
    violin_width = group_width / n_models

    # base x position of each xtick group, with extra space between the
    # "_subset" block, the pdbid block, and the "overall" tick
    BLOCK_GAP = 1.0
    group_centers = []
    c = 0.0
    for g_i in range(n_groups):
        group_centers.append(c)
        c += 1.0
        if g_i == len(PDBIDS) - 1:            # after the "_subset" block
            c += BLOCK_GAP
        if g_i == 2 * len(PDBIDS) - 1:        # after the pdbid block
            c += BLOCK_GAP
    group_centers = np.array(group_centers)

    # bump all fontsizes
    plt.rcParams.update({
        'font.size': 16,
        'axes.labelsize': 22,
        'axes.titlesize': 22,
        'xtick.labelsize': 17,
        'ytick.labelsize': 17,
        'legend.fontsize': 16,
    })

    ensemble_lines = ['metric\tkey\tmodel\tensemble_score']

    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(max(8, n_groups * 1.4), 4 * len(metrics)),
                             sharex=True)

    for ax, metric in zip(axes, metrics):

        for m_i, model in enumerate(models):
            color = MODEL_TO_COLOR[model]
            offset = (m_i - (n_models - 1) / 2) * violin_width

            violin_positions = []
            violin_datasets = []
            star_positions = []
            star_values = []

            for g_i, key in enumerate(xticks):
                pos = group_centers[g_i] + offset

                # one metric value per model_idx -> the spread of the violin
                vals = np.array([
                    compute_metric(all_true_and_pred[model][model_idx][key]['true'],
                                   all_true_and_pred[model][model_idx][key]['pred'],
                                   metric)
                    for model_idx in range(10)
                ])
                vals = vals[~np.isnan(vals)]

                # ensemble: mean the 10 model_idx predictions, then score once
                ens_pred = np.mean([all_true_and_pred[model][model_idx][key]['pred']
                                    for model_idx in range(10)], axis=0)
                true = all_true_and_pred[model][0][key]['true']
                ens_val = compute_metric(true, ens_pred, metric)

                if len(vals) >= 2:
                    violin_positions.append(pos)
                    violin_datasets.append(vals)
                if not np.isnan(ens_val):
                    star_positions.append(pos)
                    star_values.append(ens_val)
                ensemble_lines.append(f'{metric}\t{key}\t{model}\t{ens_val:.4f}')

            if violin_datasets:
                parts = ax.violinplot(violin_datasets, positions=violin_positions,
                                      widths=violin_width, showmeans=False,
                                      showmedians=False, showextrema=False)
                for pc in parts['bodies']:
                    pc.set_facecolor(color)
                    pc.set_edgecolor('black')
                    pc.set_linewidth(0.5)
                    pc.set_alpha(0.7)

            ax.scatter(star_positions, star_values, marker='*', s=200,
                       color=color, edgecolor='black', linewidth=0.5, zorder=5)

        ax.set_ylabel(METRIC_TO_PRETTY_NAME.get(metric, metric))
        ax.set_xticks(group_centers)
        ax.set_xticklabels(xticks, rotation=45, ha='right')
        ax.grid(axis='y', ls=':', alpha=0.4)
        if metric == 'auroc':
            ax.axhline(0.5, ls='--', color='gray', lw=0.8)

    # model legend: plain rectangular color patches (no outline) + ensemble star
    handles = [Patch(facecolor=MODEL_TO_COLOR[m], edgecolor='none',
                     label=MODEL_TO_PRETTY_NAME.get(m, m)) for m in models]
    handles.append(plt.Line2D([0], [0], marker='*', linestyle='', markerfacecolor='white',
                              markeredgecolor='black', markersize=14, label='ensemble'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               framealpha=0.9, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle('Megascale Test Set', fontsize=24)

    fig.tight_layout(rect=[0, 0.04, 1, 0.99])
    fig.savefig('single_model_spread_plot.png', dpi=200, bbox_inches='tight')
    fig.savefig('single_model_spread_plot.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)

    with open('single_model_spread_ensemble_scores.txt', 'w') as f:
        f.write('\n'.join(ensemble_lines) + '\n')

    print('Saved figure to single_model_spread_plot.png')
    print('Saved ensemble scores to single_model_spread_ensemble_scores.txt')

