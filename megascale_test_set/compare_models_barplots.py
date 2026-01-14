
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from gridplot_per_mutation_comparison import (
    get_model_df_and_pred_column,
    get_auroc_and_f1_grids__bucketed_by_size,
    get_recall_and_precision_grids__bucketed_by_size,
    SIZE_BUCKETS_IN_ORDER,
    AA_TO_SIZE_BUCKET,
)

import matplotlib.cm as cm

color_list = cm.get_cmap('tab20').colors
# color_list = plt.get_cmap('tab20').colors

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

def get_recall_precision_f1__bucketed_by_size(df):

    keys = [get_key('small', 'large'), 'similar sizes', get_key('large', 'small')]

    true_pos = {key: 0 for key in keys}
    pred_pos = {key: 0 for key in keys}
    true_and_pred_pos = {key: 0 for key in keys}

    for i, row in df.iterrows():
        ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
        bucket_wt, bucket_mt = AA_TO_SIZE_BUCKET[ol_wt], AA_TO_SIZE_BUCKET[ol_mut]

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



if __name__ == '__main__':

    outdir = 'barplots'
    os.makedirs(outdir, exist_ok=True)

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

    for models_to_show in ['zeroshot_plus_finetuned']:

        models = models_dict[models_to_show]
        
        colors = [model_to_color[model] for model in models]


        ## reduced plot: onlt small-->large, large-->small, similar sizes (small-->small, medium-->medium, large-->large)

        results = {
            'recall': [],
            'precision': [],
            'F1-score': [],
        }

        for model in models:

            df, pred_column = get_model_df_and_pred_column(model, 0.0)

            keys, recall, precision, f1 = get_recall_precision_f1__bucketed_by_size(df)

            results['recall'].append(recall)
            results['precision'].append(precision)
            results['F1-score'].append(f1)
        

        fontsize = 18

        for metric in results:

            ncols = len(keys)
            nrows = 1
            fig, axs = plt.subplots(figsize=(ncols*2.7, nrows*3), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

            for col in range(ncols):
                ax = axs[col]

                key = keys[col]
                scores = [res[key] for res in results[metric]] # gather them for all models

                ax.bar(models, scores, color=colors)
                ax.grid(axis='y', ls='--', alpha=0.5)
                ax.set_xticks([])
                ax.tick_params(axis='y', labelsize=fontsize-2)
                ax.set_title(key, fontsize=fontsize+2)
                if col == 0: ax.set_ylabel(metric, fontsize=fontsize+2)
            
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{models_to_show}__{metric}.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{models_to_show}__{metric}.pdf'), dpi=300, bbox_inches='tight')
            plt.close()
        
        ## precision-recall-f1 plot for main text

        ncols = len(keys)
        nrows = 3
        fig, axs = plt.subplots(figsize=(ncols*2.7 + 1, nrows*2.7), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

        for row, metric in enumerate(['precision', 'recall', 'F1-score']):

            for col in range(ncols):
                ax = axs[row, col]

                key = keys[col]
                scores = [res[key] for res in results[metric]] # gather them for all models

                ax.bar(models, scores, color=colors)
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

        joiner = ' '
        entries = {
            'small ': joiner.join(['G', 'A', 'S', 'C', 'T', 'P', 'D']),
            'medium': joiner.join(['N', 'V', 'E', 'Q', 'L', 'I']),
            'large ': joiner.join(['M', 'H', 'K', 'F', 'R', 'Y', 'W']),
        }

        handles = [Line2D([], [], color='none',
                        label=f"{word:<10} {value}")  # left-align word, add spaces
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


        plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{models_to_show}__precision_and_recall_and_f1.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size__{models_to_show}__precision_and_recall_and_f1.pdf'), dpi=300, bbox_inches='tight')
        plt.close()

        exit(1)

        ## full plot (9x9)

        results = {
            'recall': [],
            'precision': [],
            'F1-score': [],
        }

        for model in models:

            df, pred_column = get_model_df_and_pred_column(model, 0.0)

            keys, recall, precision, f1 = get_recall_precision_f1__bucketed_by_size__full(df)

            results['recall'].append(recall)
            results['precision'].append(precision)
            results['F1-score'].append(f1)
        

        fontsize = 18

        for metric in results:

            ncols = 3
            nrows = len(keys) // ncols
            fig, axs = plt.subplots(figsize=(ncols*3.0, nrows*3.0), ncols=ncols, nrows=nrows, sharex=True, sharey=True)

            for i, key in enumerate(keys):
                col = i % ncols
                row = i // ncols
                ax = axs[row, col]

                scores = [res[key] for res in results[metric]] # gather them for all models

                ax.bar(models, scores, color=colors)
                ax.grid(axis='y', ls='--', alpha=0.5)
                ax.set_xticks([])
                ax.tick_params(axis='y', labelsize=fontsize-2)
                ax.set_title(key, fontsize=fontsize+1)
                if col == 0: ax.set_ylabel(metric, fontsize=fontsize+1)
            
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size_full__{models_to_show}__{metric}.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(outdir, f'barplots_bucketed_by_size_full__{models_to_show}__{metric}.pdf'), dpi=300, bbox_inches='tight')
            plt.close()


