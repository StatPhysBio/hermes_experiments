
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


from gridplot_per_mutation_comparison import (
    get_model_df_and_pred_column,
)

def get_aas_by_vdw_volume():
    df = pd.read_csv('../average_prediction_matrices/aa_properties/aminoacid_properties.csv')
    sorting_indices = np.argsort(df['V22'])
    sorted_aa = df['abbr'][sorting_indices].values
    sorted_vdw = df['V22'][sorting_indices].values
    return sorted_aa, sorted_vdw

def plot_distribution_of_mutation_buckets(ax, mutation_list, score_list, fontsize):

    keys = [get_key('small', 'large'), 'similar sizes', get_key('large', 'small')]
    colors     = ["#0072B2", "#D55E00", "#009E73"]
    linestyles = ["-", "--", ":"]

    key_to_scores = {key: [] for key in keys}

    for mut, score in zip(mutation_list, score_list):
        ol_wt, ol_mut = mut[0], mut[-1]
        bucket_wt, bucket_mt = AA_TO_SIZE_BUCKET[ol_wt], AA_TO_SIZE_BUCKET[ol_mut]

        if bucket_wt == bucket_mt:
            key = 'similar sizes'
        elif bucket_wt == 'medium' or bucket_mt == 'medium':
            continue
        else:
            key = get_key(bucket_wt, bucket_mt)
        
        key_to_scores[key].append(score)

    samples = [np.array(key_to_scores[key]) for key in keys]
    labels = keys
    
    x_grid = np.linspace(
        min(s.min() for s in samples) - 1,
        max(s.max() for s in samples) + 1,
        500,
    )
    
    for data, label, c, ls in zip(samples, labels, colors, linestyles):
        n = len(data)
        kde = gaussian_kde(data)
        # Scale density by sample count so area is proportional to n n
        density_scaled = kde(x_grid) * n
        ax.plot(x_grid, density_scaled, color=c, ls=ls, lw=2,
                label=f"{label}\n(n={n:,})")
        ax.fill_between(x_grid, density_scaled, alpha=0.12, color=c)

        # # rug plot
        # ax.plot(data, np.full_like(data, -1.5), "|", color=c,
        #         alpha=0.3, ms=6, mew=0.8)
    
    ax.legend(fontsize=fontsize-4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, ls='--', color='black')


SIZE_BUCKETS_IN_ORDER = ['small', 'medium', 'large']

# import matplotlib.cm as cm
# color_list = cm.get_cmap('tab20').colors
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

model_to_color = {
    'thermompnn': brown,
    'proteinmpnn_v_48_030': gray,

    'hermes_py_050': blue,
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': pink,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange,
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

def get_recall_precision_f1__bucketed_by_size(df, aa_to_size_bucket):

    keys = [get_key('small', 'large'), 'similar sizes', get_key('large', 'small')]

    true_pos = {key: 0 for key in keys}
    pred_pos = {key: 0 for key in keys}
    true_and_pred_pos = {key: 0 for key in keys}

    for i, row in df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = aa_to_size_bucket[ol_wt], aa_to_size_bucket[ol_mut]

        if bucket_wt == bucket_mt:
            key = 'similar sizes'
        elif bucket_wt == 'medium' or bucket_mt == 'medium':
            continue
        else:
            key = get_key(bucket_wt, bucket_mt)

        true_pos[key] += row['true_stabilizing']
        pred_pos[key] += row['predicted_stabilizing']
        true_and_pred_pos[key] += row['true_stabilizing'] and row['predicted_stabilizing']
    
    recall, precision, f1 = {}, {}, {}
    for key in keys:
        recall[key] = true_and_pred_pos[key] / true_pos[key]
        precision[key] = true_and_pred_pos[key] / pred_pos[key]
        f1[key] = (2 * recall[key] * precision[key]) / (recall[key] + precision[key])
    
    return keys, recall, precision, f1


def get_recall_precision_f1__bucketed_by_size__full(df):

    keys = [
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

    true_pos = {key: 0 for key in keys}
    pred_pos = {key: 0 for key in keys}
    true_and_pred_pos = {key: 0 for key in keys}

    for i, row in df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = AA_TO_SIZE_BUCKET[ol_wt], AA_TO_SIZE_BUCKET[ol_mut]

        key = get_key(bucket_wt, bucket_mt)

        true_pos[key] += row['true_stabilizing']
        pred_pos[key] += row['predicted_stabilizing']
        true_and_pred_pos[key] += row['true_stabilizing'] and row['predicted_stabilizing']
    
    recall, precision, f1 = {}, {}, {}
    for key in keys:
        recall[key] = true_and_pred_pos[key] / true_pos[key]
        precision[key] = true_and_pred_pos[key] / pred_pos[key]
        f1[key] = (2 * recall[key] * precision[key]) / (recall[key] + precision[key])
    
    return keys, recall, precision, f1


def get_key(b1, b2):
    return rf'{b1} $\to$ {b2}'



AA_TO_SIZE_BUCKET_LISTS = {
    'tertiles': {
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
    },
    'tertiles_diff_boundary_1': {
        'G': 'small',
        'A': 'small',
        'S': 'small',
        'C': 'small',
        'T': 'small',
        'P': 'small',

        'D': 'medium',
        'N': 'medium',
        'V': 'medium',
        'E': 'medium',
        'Q': 'medium',
        'L': 'medium',
        'I': 'medium',
        'M': 'medium',

        'H': 'large',
        'K': 'large',
        'F': 'large',
        'R': 'large',
        'Y': 'large',
        'W': 'large'
    },
    'large_difference': {
        'G': 'small',
        'A': 'small',
        'S': 'small',
        'C': 'small',
        'T': 'small',
        'P': 'small',
        'D': 'small',
        'N': 'small',
        'V': 'small',

        'E': 'medium',
        'Q': 'medium',
        'L': 'medium',
        'I': 'medium',
        'M': 'medium',
        'H': 'medium',
        'K': 'medium',

        'F': 'large',
        'R': 'large',
        'Y': 'large',
        'W': 'large'
    },
}


if __name__ == '__main__':

    outdir = 'barplots_reduced_revision'
    os.makedirs(outdir, exist_ok=True)

    ## plot distribution of vdw volumes
    aas, vdws = get_aas_by_vdw_volume()
    plt.figure(figsize=(5, 3.5))
    plt.bar(aas, vdws)
    plt.grid(axis='y', alpha=0.5, ls='--')
    plt.ylabel('Normalized Van Der Waals\nvolume from Mei et al.', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'vdw_distribution.png'), dpi=300)
    plt.savefig(os.path.join(outdir, 'vdw_distribution.pdf'))
    plt.close()

    models_dict = {
        'zeroshot': [
            'hermes_py_050',
            'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
            'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
            'proteinmpnn_v_48_030',
        ],
        'zeroshot_plus_finetuned': [
            'hermes_py_050',
            'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
            'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
            'proteinmpnn_v_48_030',
            'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
            'hermes_py_050_ft_mega_thermompnn_ddg_st',
            'thermompnn',
            # 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st'
        ]
    }

    fontsize = 16


    # for IDENTIFIER, AA_TO_SIZE_BUCKET in AA_TO_SIZE_BUCKET_LISTS.items():

    #     SIZE_BUCKET_TO_AAS = {
    #         'small': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'small'],
    #         'medium': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'medium'],
    #         'large': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'large']
    #     }

    #     ## analyze composition of mutations within each bucket in the distillation and finetuning sets

    #     df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/casp12_relaxed_pred/train_targets-hermes_py_000.csv')
    #     mutation_list = df['variant'].values.tolist()
    #     score_list = df['score'].values.tolist()
    #     fig, ax = plt.subplots(figsize=(5.5, 4))
    #     plot_distribution_of_mutation_buckets(ax, mutation_list, score_list, fontsize
    #     ax.set_ylabel("Count density", fontsize=fontsize)
    #     ax.set_xlabel(r'HERMES-$\mathit{relaxed}$ 0.00 prediction', fontsize=fontsize)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(outdir, f'mutation_bucket_distribution__distillation_train__{IDENTIFIER}.png'), dpi=300, bbox_inches="tight")
    #     # plt.savefig(os.path.join(outdir, f'mutation_bucket_distribution__distillation_train__{IDENTIFIER}.pdf').replace('.png', '.pdf'), dpi=150, bbox_inches="tight")
    #     plt.close()

    #     df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/mega_thermompnn_neg/train_targets.csv')
    #     mutation_list = df['variant'].values.tolist()
    #     score_list = df['score'].values.tolist()
    #     fig, ax = plt.subplots(figsize=(5.5, 4))
    #     plot_distribution_of_mutation_buckets(ax, mutation_list, score_list, fontsize)
    #     ax.set_ylabel("Count density", fontsize=fontsize)
    #     ax.set_xlabel('$-\Delta\Delta G$', fontsize=fontsize)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(outdir, f'mutation_bucket_distribution__megascale_train__{IDENTIFIER}.png'), dpi=300, bbox_inches="tight")
    #     # plt.savefig(os.path.join(outdir, f'mutation_bucket_distribution__megascale_train__{IDENTIFIER}.pdf').replace('.png', '.pdf'), dpi=150, bbox_inches="tight")
    #     plt.close()


    #     ## metrics plots!

    #     for models_to_show in ['zeroshot_plus_finetuned']: # ['zeroshot', 'zeroshot_plus_finetuned']:

    #         models = models_dict[models_to_show]
            
    #         colors = [model_to_color[model] for model in models]


    #         ## reduced plot: only small-->large, large-->small, similar sizes (small-->small, medium-->medium, large-->large)

    #         results = {
    #             'recall': [],
    #             'precision': [],
    #             'F1-score': [],
    #         }

    #         for model in models:

    #             df, pred_column = get_model_df_and_pred_column(model, 0.0)

    #             keys, recall, precision, f1 = get_recall_precision_f1__bucketed_by_size(df, AA_TO_SIZE_BUCKET)

    #             results['recall'].append(recall)
    #             results['precision'].append(precision)
    #             results['F1-score'].append(f1)
            
    #         fontsize = 18

    #         ## precision-recall-f1 plot for main text

    #         ncols = len(keys)
    #         nrows = 3
    #         fig, axs = plt.subplots(figsize=(ncols*2.7 + 1, nrows*2.7), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

    #         for row, metric in enumerate(['precision', 'recall', 'F1-score']):

    #             for col in range(ncols):
    #                 ax = axs[row, col]

    #                 key = keys[col]
    #                 scores = [res[key] for res in results[metric]] # gather them for all models

    #                 ax.bar(models, scores, color=colors)

    #                 ax.grid(axis='y', ls='--', alpha=0.5)
    #                 ax.set_xticks([])
    #                 ax.tick_params(axis='y', labelsize=fontsize-2)
    #                 if row == 0: ax.set_title(key, fontsize=fontsize+2)
    #                 if col == 0: ax.set_ylabel(metric, fontsize=fontsize+2)
                
    #         plt.tight_layout()

    #         plt.subplots_adjust(
    #             right=0.80,
    #         )

    #         ## legend 1: models

    #         from matplotlib.patches import Patch

    #         model_names = [MODEL_TO_PRETTY_NAME[model] for model in models]
    #         handles = [Patch(facecolor=c, label=m) for m, c in zip(model_names, colors)]

    #         # place legend to the right of the plot, 3/4 of the way up
    #         fig.legend(
    #             handles=handles,
    #             loc='center left',
    #             bbox_to_anchor=(0.81, 0.70),
    #             fontsize=fontsize-3,
    #             frameon=False,
    #         )

    #         ## legend 2: amino-acid sizes

    #         from matplotlib.lines import Line2D

    #         joiner = ' '
    #         entries = {
    #             'small ': joiner.join(SIZE_BUCKET_TO_AAS['small']),
    #             'medium': joiner.join(SIZE_BUCKET_TO_AAS['medium']),
    #             'large ': joiner.join(SIZE_BUCKET_TO_AAS['large']),
    #         }

    #         handles = [Line2D([], [], color='none',
    #                         label=f"{word:<10} {value}")  # left-align word, add spaces
    #                 for word, value in entries.items()]

    #         fig.legend(
    #             handles=handles,
    #             loc='center left',
    #             bbox_to_anchor=(0.84, 0.25),
    #             frameon=False,
    #             fontsize=fontsize-2,
    #             handlelength=0,
    #             handletextpad=0,
    #         )


    #         plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{IDENTIFIER}__{models_to_show}__precision_and_recall_and_f1.png'), dpi=300, bbox_inches='tight')
    #         # plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{IDENTIFIER}__{models_to_show}__precision_and_recall_and_f1.pdf'), dpi=300, bbox_inches='tight')
    #         plt.close()



    ## precision-recall-f1 plot for main text - with sensitivity analysis

    models_to_show = 'zeroshot_plus_finetuned'

    models = models_dict[models_to_show]
    
    colors = [model_to_color[model] for model in models]

    results = {
        'recall': {},
        'precision': {},
        'F1-score': {},
    }

    ncols = 3
    nrows = 2
    fig, axs = plt.subplots(figsize=(ncols*4, nrows*3.5), ncols=ncols, nrows=nrows, sharex=False, sharey=False)

    for col, (IDENTIFIER, AA_TO_SIZE_BUCKET) in enumerate(AA_TO_SIZE_BUCKET_LISTS.items()):

        SIZE_BUCKET_TO_AAS = {
            'small': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'small'],
            'medium': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'medium'],
            'large': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'large']
        }

        ## reduced plot: only small-->large, large-->small, similar sizes (small-->small, medium-->medium, large-->large)

        results['recall'][IDENTIFIER] = []
        results['precision'][IDENTIFIER] = []
        results['F1-score'][IDENTIFIER] = []

        for model in models:

            df, pred_column = get_model_df_and_pred_column(model, 0.0)

            keys, recall, precision, f1 = get_recall_precision_f1__bucketed_by_size(df, AA_TO_SIZE_BUCKET)

            results['recall'][IDENTIFIER].append(recall)
            results['precision'][IDENTIFIER].append(precision)
            results['F1-score'][IDENTIFIER].append(f1)


        ## analyze composition of mutations within each bucket in the distillation and finetuning sets

        df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/casp12_relaxed_pred/train_targets-hermes_py_050.csv')
        mutation_list = df['variant'].values.tolist()
        score_list = df['score'].values.tolist()
        plot_distribution_of_mutation_buckets(axs[0, col], mutation_list, score_list, fontsize)
        if col == 0: axs[0, col].set_ylabel("Count density", fontsize=fontsize)
        axs[0, col].set_xlabel(r'HERMES-$\mathit{relaxed}$ 0.50 pred.', fontsize=fontsize)

        df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/mega_thermompnn_neg/train_targets.csv')
        mutation_list = df['variant'].values.tolist()
        score_list = df['score'].values.tolist()
        plot_distribution_of_mutation_buckets(axs[1, col], mutation_list, score_list, fontsize)
        if col == 0: axs[1, col].set_ylabel("Count density", fontsize=fontsize)
        axs[1, col].set_xlabel('$-\Delta\Delta G$', fontsize=fontsize-1)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'mutation_bucket_distributions.png'), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(outdir, f'mutation_bucket_distributions.pdf'), dpi=300, bbox_inches="tight")
    plt.close()


    ncols = len(keys)
    nrows = 3
    fig, axs = plt.subplots(figsize=(ncols*2.7 + 1, nrows*2.7), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

    for row, metric in enumerate(['precision', 'recall', 'F1-score']):

        for col in range(ncols):
            ax = axs[row, col]

            key = keys[col]

            scores = {
                identifier: [res[key] for res in results[metric][identifier]]
                for identifier in AA_TO_SIZE_BUCKET_LISTS.keys()
            }

            scores_mean = np.mean(np.vstack([scores[identifier] for identifier in AA_TO_SIZE_BUCKET_LISTS.keys()]), axis=0)

            ax.bar(models, scores_mean, color=colors, alpha=0.7)

            # scatter points for each sensitivity analysis, with some spacing on the x-axis to prevent overlap
            for i, model in enumerate(models):
                x = i  # x-coordinate for this model
                for j, identifier in enumerate(AA_TO_SIZE_BUCKET_LISTS.keys()):
                    y = scores[identifier][i]
                    ax.scatter(x + (j - 1) * 0.1, y, color=colors[i], alpha=0.5, edgecolor='k', s=50)
            
            ax.grid(axis='y', ls='--', alpha=0.5)
            ax.set_xticks([])
            ax.tick_params(axis='y', labelsize=fontsize-2)
            if row == 0: ax.set_title(key, fontsize=fontsize+2)
            if col == 0: ax.set_ylabel(metric, fontsize=fontsize+2)
        
    plt.tight_layout()

    plt.subplots_adjust(
        right=0.80,
    )

    ## legend 1: models

    from matplotlib.patches import Patch

    model_names = [MODEL_TO_PRETTY_NAME[model] for model in models]
    handles = [Patch(facecolor=c, label=m) for m, c in zip(model_names, colors)]

    # place legend to the right of the plot, 3/4 of the way up
    fig.legend(
        handles=handles,
        loc='center left',
        bbox_to_anchor=(0.81, 0.70),
        fontsize=fontsize-3,
        frameon=False,
    )

    ## legend 2: amino-acid sizes

    from matplotlib.lines import Line2D



    for col, (IDENTIFIER, AA_TO_SIZE_BUCKET) in enumerate(AA_TO_SIZE_BUCKET_LISTS.items()):

        SIZE_BUCKET_TO_AAS = {
            'small': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'small'],
            'medium': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'medium'],
            'large': [aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'large']
        }

    joiner = ' '

    entries = {
        'small ': '\n  '.join([joiner.join([aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'small']) for AA_TO_SIZE_BUCKET in AA_TO_SIZE_BUCKET_LISTS.values()]),
        'medium': '\n  '.join([joiner.join([aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'medium']) for AA_TO_SIZE_BUCKET in AA_TO_SIZE_BUCKET_LISTS.values()]),
        'large ': '\n  '.join([joiner.join([aa for aa, bucket in AA_TO_SIZE_BUCKET.items() if bucket == 'large']) for AA_TO_SIZE_BUCKET in AA_TO_SIZE_BUCKET_LISTS.values()]),
    }

    handles = [Line2D([], [], color='none',
                    label=f"{word}\n  {value}\n")  # left-align word, add spaces
            for word, value in entries.items()]

    fig.legend(
        handles=handles,
        loc='center left',
        bbox_to_anchor=(0.84, 0.25),
        frameon=False,
        fontsize=fontsize-2,
        handlelength=0,
        handletextpad=0,
    )


    plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__all__{models_to_show}__precision_and_recall_and_f1.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__all__{models_to_show}__precision_and_recall_and_f1.pdf'), dpi=300, bbox_inches='tight')
    plt.close()
