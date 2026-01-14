
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

from typing import *

from utils import get_model_json_results



def make_radial_plot(results: dict,
                    datasets: list,
                    models_to_consider_per_dataset: list[list],
                    models_for_legend,
                    metrics: list,
                    filepath: str,
                    show_worst: bool = True,
                    show_best: bool = True,
                    colsize: float = 6.5,
                    rowsize: float = 6.5,
                    fontsize: int = 20):
    
    assert len(datasets) == len(models_to_consider_per_dataset)

    ncols = len(datasets)
    nrows = 1
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*colsize, nrows*rowsize), sharex=True, sharey=True, subplot_kw=dict(polar=True))

    for i, (dataset, models_to_consider) in enumerate(zip(datasets, models_to_consider_per_dataset)):

        num_metrics = len(metrics)
        angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
        angles += angles[1]/2
        angles = angles.tolist()
        angles += angles[:1]

        if ncols == 1 and nrows == 1:
            ax = axs
        elif ncols == 1 or nrows == 1:
            ax = axs[i]
        else:
            ax = axs[i // nrows, i % ncols]


        # ax.set_ylim(-0.1, 0.6)

        # ax.set_title(dataset, fontsize=18)

        for model in models_to_consider:
            values = [results[dataset][model][metric] for metric in metrics]
            values += values[:1]
            ax.plot(angles, values, marker=MODEL_TO_MARKER[model], ms=10, color=MODEL_TO_COLOR[model], label=MODEL_TO_PRETTY_NAME[model], linewidth=2) #, ls='')
            ax.fill(angles, values, alpha=0.075, color=MODEL_TO_COLOR[model])

        ax.set_yticklabels([])
        # ax.tick_params(axis='y', which='both', labelsize=12)

        # add text next to the points with the best values, make sure the text is readable, towards the outside of the points
        best_values = []
        worst_values = []
        best_models = []
        worst_models = []
        for metric in metrics:
            best_value = -1
            worst_value = 2
            best_model = None
            worst_model = None
            for model in models_to_consider:
                value = results[dataset][model][metric]
                if value >= best_value:
                    best_value = value
                    best_model = model
                if value <= worst_value:
                    worst_value = value
                    worst_model = model
            best_values.append(best_value)
            best_models.append(best_model)
            worst_values.append(worst_value)
            worst_models.append(worst_model)
    
        if show_best:
            for angle, value, model in zip(angles[:-1], best_values, best_models):
                x = np.degrees(angle)
                if x <= 90 or x >= 270:
                    ha = 'left'
                else:
                    ha = 'right'
                shift = 0.12
                ax.text(angle - shift, value + shift, f'{value:.2f}', ha='center', va='center', fontsize=fontsize-1, color=MODEL_TO_COLOR[model])
        
        if show_worst:
            for angle, value, model in zip(angles[:-1], worst_values, worst_models):
                x = np.degrees(angle)
                if x <= 90 or x >= 270:
                    ha = 'left'
                else:
                    ha = 'right'
                shift = 0.12
                ax.text(angle, max(0, value - shift), f'{value:.2f}', ha='center', va='center', fontsize=fontsize-4, color=MODEL_TO_COLOR[model])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=fontsize)

        # Adjust the labels so they are outside the plot and readable
        for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
            x_angle = np.degrees(angle)
            if x_angle <= 90 or x_angle >= 270:
                label.set_horizontalalignment('left')
            else:
                label.set_horizontalalignment('right')
            
            # Rotating the text and offsetting it to place it outside
            label.set_rotation(x_angle)
            label.set_rotation_mode('anchor')
            label.set_fontsize(fontsize-1)
    
        # make legend, put it right underneath the plot
        handles = [Line2D([0], [0], marker=MODEL_TO_MARKER[model], ms=10, color=MODEL_TO_COLOR[model], lw=2, label=MODEL_TO_PRETTY_NAME[model]) for model in models_for_legend]
        ax.legend(handles=handles, loc='upper center', fontsize=fontsize-1, bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)

    plt.tight_layout()
    # make layout tighter between subplots
    # plt.subplots_adjust(hspace=-0.38, wspace=-0.38)
    if filepath.endswith('.png') or filepath.endswith('.pdf'):
        filepath = filepath[:-4]
    plt.savefig(filepath + '.png', bbox_inches='tight')
    plt.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.show()


metrics = ['pearsonr', 'spearmanr', 'accuracy', 'auroc', 'precision', 'recall', 'f1-score']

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
}

MODEL_TO_MARKER = {
    'stability_oracle': 'P',

    'proteinmpnn_v_48_002': 'D',
    'proteinmpnn_v_48_030': 'D',

    'hermes_py_000': 'o',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_000_ft_cdna117k_ddg_st': 's',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',

    'hermes_py_050': 'o',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_050_ft_cdna117k_ddg_st': 's',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',

}

# MODEL_TO_PRETTY_NAME = {
#     'stability_oracle': 'Stability-Oracle + cDNA117k',

#     'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
#     'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

#     'hermes_py_000': 'HERMES-fixed 0.00',
#     'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': 'HERMES-FT_relaxed 0.00',
#     'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.00',
#     'hermes_py_000_ft_cdna117k_ddg_st': 'HERMES-fixed 0.00 + cDNA117k',
#     'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.00 + cDNA117k',
#     'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 'HERMES-FT_relaxed 0.00 + cDNA117k',

#     'hermes_py_050': 'HERMES-fixed 0.50',
#     'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES-FT_relaxed 0.50',
#     'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.50',
#     'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES-fixed 0.50 + cDNA117k',
#     'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.50 + cDNA117k',
#     'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 'HERMES-FT_relaxed 0.50 + cDNA117k',

# }

# MODEL_TO_PRETTY_NAME = {
#     'stability_oracle': r'Stability-Oracle ($\Delta\Delta G$ fine-tuning)',

#     'proteinmpnn_v_48_030': 'ProteinMPNN',

#     'hermes_py_050': r'HERMES-$\mathit{fixed}$',
#     'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{FT\_relaxed}$',
#     'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$',
#     'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ + $\Delta\Delta G$ fine-tuning',
# }

MODEL_TO_PRETTY_NAME = {
    'stability_oracle': 'Stability-Oracle (+ cDNA117k)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + cDNA117k',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + cDNA117k',
}

os.makedirs('plots', exist_ok=True)

dataset = 'T2837'

# models_all = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_cdna117k_ddg_st', 'stability_oracle']

# all_results = {dataset: {}}
# for model in models_all:

#     curr_results = get_model_json_results(model)

#     all_results[dataset][model] = {
#         "pearsonr": -curr_results['overall']['pearson'][0],
#         "spearmanr": -curr_results['overall']['spearman'][0],
#         "accuracy": curr_results['overall']['accuracy'],
#         "recall": curr_results['overall']['recall'],
#         "precision": curr_results['overall']['precision'],
#         "auroc": curr_results['overall']['auroc'],
#         "f1-score": curr_results['overall']['f1_score'] if 'f1_score' in curr_results['overall'] else (2 * curr_results['overall']['precision'] * curr_results['overall']['recall'])/(curr_results['overall']['precision'] + curr_results['overall']['recall']),
#     }

# models_subsets = [models_all[:i] for i in range(1, len(models_all)+1)]
# dataset_list = [dataset for _ in range(len(models_subsets))]
# make_radial_plot(all_results, dataset_list,
#                             models_subsets,
#                             models_all,
#                             metrics,
#                             f'plots/t2837_radial_plot_for_presentation__all',
#                             show_worst=False,
#                             show_best=True,
#                             colsize=7,
#                             rowsize=7,
#                             fontsize=20)


# models_hermes = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_cdna117k_ddg_st']
# models_subsets = [models_hermes[:i] for i in range(1, len(models_hermes)+1)]
# dataset_list = [dataset for _ in range(len(models_subsets))]
# make_radial_plot(all_results, dataset_list,
#                             models_subsets,
#                             models_all,
#                             metrics,
#                             f'plots/t2837_radial_plot_for_presentation__hermes',
#                             show_worst=False,
#                             show_best=True,
#                             colsize=7,
#                             rowsize=7,
#                             fontsize=20)


# models_zeroshot = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030']
# models_subsets = [models_zeroshot[:i] for i in range(1, len(models_zeroshot)+1)]
# dataset_list = [dataset for _ in range(len(models_subsets))]
# make_radial_plot(all_results, dataset_list,
#                             models_subsets,
#                             models_all,
#                             metrics,
#                             f'plots/t2837_radial_plot_for_presentation__zeroshot',
#                             show_worst=False,
#                             show_best=True,
#                             colsize=7,
#                             rowsize=7,
#                             fontsize=20)


# models_finetuned = ['hermes_py_050_ft_cdna117k_ddg_st', 'stability_oracle']
# models_subsets = [models_finetuned[:i] for i in range(1, len(models_finetuned)+1)]
# dataset_list = [dataset for _ in range(len(models_subsets))]
# make_radial_plot(all_results, dataset_list,
#                             models_subsets,
#                             models_all,
#                             metrics,
#                             f'plots/t2837_radial_plot_for_presentation__finetuned',
#                             show_worst=False,
#                             show_best=True,
#                             colsize=7,
#                             rowsize=7,
#                             fontsize=20)

# exit(1)



for with_noise in [True, False]:

    noise_hermes = '050' if with_noise else '000'
    noise_proteinmpnn = '030' if with_noise else '002'

    models = [f'proteinmpnn_v_48_{noise_proteinmpnn}', f'hermes_py_{noise_hermes}', f'hermes_py_{noise_hermes}__relaxed_nrep1_ens1_nowt_side12_bb0', f'hermes_py_{noise_hermes}_ft_casp12_perc0p5_relaxed_pred']

    all_results = {dataset: {}}
    for model in models:

        curr_results = get_model_json_results(model)

        all_results[dataset][model] = {
            "pearsonr": -curr_results['overall']['pearson'][0],
            "spearmanr": -curr_results['overall']['spearman'][0],
            "accuracy": curr_results['overall']['accuracy'],
            "recall": curr_results['overall']['recall'],
            "precision": curr_results['overall']['precision'],
            "auroc": curr_results['overall']['auroc'],
            "f1-score": curr_results['overall']['f1_score'] if 'f1_score' in curr_results['overall'] else (2 * curr_results['overall']['precision'] * curr_results['overall']['recall'])/(curr_results['overall']['precision'] + curr_results['overall']['recall']),
        }

    make_radial_plot(all_results, [dataset],
                                [models],
                                models,
                                metrics,
                                f'plots/t2837_radial_plot_of_fixed_vs_relaxed_BASE_models_for_noise={with_noise}')



for with_noise in [True, False]:

    noise_hermes = '050' if with_noise else '000'
    noise_proteinmpnn = '030' if with_noise else '002'

    models = ['stability_oracle', f'hermes_py_{noise_hermes}_ft_cdna117k_ddg_st', f'hermes_py_{noise_hermes}_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0', f'hermes_py_{noise_hermes}_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st']


    all_results = {dataset: {}}
    for model in models:

        curr_results = get_model_json_results(model)

        all_results[dataset][model] = {
            "pearsonr": -curr_results['overall']['pearson'][0],
            "spearmanr": -curr_results['overall']['spearman'][0],
            "accuracy": curr_results['overall']['accuracy'],
            "recall": curr_results['overall']['recall'],
            "precision": curr_results['overall']['precision'],
            "auroc": curr_results['overall']['auroc'],
            "f1-score": curr_results['overall']['f1_score'] if 'f1_score' in curr_results['overall'] else (2 * curr_results['overall']['precision'] * curr_results['overall']['recall'])/(curr_results['overall']['precision'] + curr_results['overall']['recall']),
        }

    make_radial_plot(all_results, [dataset],
                                [models],
                                models,
                                metrics,
                                f'plots/t2837_radial_plot_of_fixed_vs_relaxed_FINETUNED_models_for_noise={with_noise}')

