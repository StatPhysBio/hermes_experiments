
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




def make_radial_plot(
        strata: list,
        models_in_order: list,
        model_to_stratum_to_metrics: dict,
        metrics: list,
        filepath: str,
        ncols: int, # nrows will be len(models_in_order) // nrows + 1
        show_worst: bool = True,
        show_best: bool = True,
        colsize: float = 6.5,
        rowsize: float = 6.5,
        fontsize: int = 20
):
    
    nrows = len(models_in_order) // ncols + 1
    num_leftover_axes = ncols - (len(models_in_order) % ncols)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*colsize, nrows*rowsize), sharex=True, sharey=True, subplot_kw=dict(polar=True))

    for i, model in enumerate(models_in_order):

        base_color = MODEL_TO_COLOR[model]
        colors = [lighten_color(base_color), darken_color(base_color)]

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

        for stratum, color in zip(strata, colors):

            values = [model_to_stratum_to_metrics[model][stratum][metric] for metric in metrics]
            values += values[:1]

            alpha_border = 0.75
            alpha_fill = 0.075

            ax.plot(angles, values, marker=MODEL_TO_MARKER[model], ms=10, color=color, linewidth=2, alpha=alpha_border) #, ls='')
            ax.fill(angles, values, alpha=alpha_fill, color=color)

        ax.set_yticklabels([])
        # ax.tick_params(axis='y', which='both', labelsize=12)

        # add text next to the points with the best values, make sure the text is readable, towards the outside of the points
        best_values = []
        worst_values = []
        best_strata = []
        worst_strata = []
        for metric in metrics:
            best_value = -1
            worst_value = 2
            best_stratum = None
            worst_stratum = None
            for stratum in strata:
                value = model_to_stratum_to_metrics[model][stratum][metric]
                if value >= best_value:
                    best_value = value
                    best_stratum = stratum
                if value <= worst_value:
                    worst_value = value
                    worst_stratum = stratum
            best_values.append(best_value)
            best_strata.append(best_stratum)
            worst_values.append(worst_value)
            worst_strata.append(worst_stratum)
    
        if show_best:
            for angle, value, stratum in zip(angles[:-1], best_values, best_strata):
                x = np.degrees(angle)
                if x <= 90 or x >= 270:
                    ha = 'left'
                else:
                    ha = 'right'
                shift = 0.12
                ax.text(angle - shift, value + shift, f'{value:.2f}', ha='center', va='center', fontsize=fontsize-1, color=colors[strata.index(stratum)])
        
        if show_worst:
            for angle, value, stratum in zip(angles[:-1], worst_values, worst_strata):
                x = np.degrees(angle)
                if x <= 90 or x >= 270:
                    ha = 'left'
                else:
                    ha = 'right'
                shift = 0.12
                ax.text(angle, max(0, value - shift), f'{value:.2f}', ha='center', va='center', fontsize=fontsize-4, color=colors[strata.index(stratum)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=fontsize)
        ax.set_ylim(0, 1)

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
    
    # make legend, put it in the lower center-right
    handles = [Line2D([0], [0], marker=MODEL_TO_MARKER[model], ms=10, color=MODEL_TO_COLOR[model], lw=2, label=MODEL_TO_PRETTY_NAME[model]) for model in models_in_order]
    fig.legend(handles=handles, loc='lower left', fontsize=fontsize-1, bbox_to_anchor=(0.40, 0.11), ncol=1, frameon=False)

    handles = [
        Line2D([0], [0], color="none"),
        Line2D([0], [0], color="none")
    ]
    labels = [f"lighter color: {strata[0]} | {int(model_to_stratum_to_metrics[model][strata[0]]['prop_stabilizing'] * 100)}% stabilizing", f"darker color: {strata[1]} | {int(model_to_stratum_to_metrics[model][strata[1]]['prop_stabilizing'] * 100)}% stabilizing"]
    fig.legend(handles, labels, handlelength=0, handletextpad=0, loc='upper left', fontsize=fontsize-1, bbox_to_anchor=(0.40, 0.11), ncol=1, frameon=False)

    # turn off leftover axes
    for i in range(len(models_in_order), len(models_in_order) + num_leftover_axes):
        axs.flatten()[i].set_visible(False)
    
    plt.suptitle('T2837', fontweight='bold', fontsize=fontsize+4)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.50)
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

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,
    'hermes_py_050_untrained_ft_cdna117k_ddg_st': brown,
}

def darken_color(color, factor=0.5):
    """
    Darken an RGB color by multiplying it by a factor < 1.

    Parameters
    ----------
    color : tuple
        RGB tuple with components in [0, 1]
    factor : float
        Darkening factor. 1.0 = no change. Smaller = darker.

    Returns
    -------
    tuple
        Darkened RGB tuple
    """
    return tuple(max(min(c * factor, 1.0), 0.0) for c in color)

def lighten_color(color, factor=0.2):
    return tuple(c + (1 - c) * factor for c in color)


MODEL_TO_MARKER = {
    'stability_oracle': 'P',
    'thermompnn': 'P',

    'proteinmpnn_v_48_002': 'D',
    'proteinmpnn_v_48_030': 'D',

    'hermes_py_000': 'o',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_000_ft_cdna117k_ddg_st': 's',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': 'd',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'd',

    'hermes_py_050': 'o',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_050_ft_cdna117k_ddg_st': 's',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'd',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'd',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': 'd',
    'hermes_py_050_untrained_ft_cdna117k_ddg_st': 'd',
}

MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN (+ Megascale)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + Megascale',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50 + Megascale',
    'hermes_py_050_untrained_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50 + cDNA117k',
}

os.makedirs('plots', exist_ok=True)

for strata in [
    ['surface', 'core'],
    ['surface-hydrophobic-to-hydrophobic', 'core-hydrophobic-to-hydrophobic'],
    ['surface-hydrophobic-to-hydrophilic', 'core-hydrophobic-to-hydrophilic'],
    ['surface-hydrophilic-to-hydrophobic', 'core-hydrophilic-to-hydrophobic'],
    ['surface-hydrophilic-to-hydrophilic', 'core-hydrophilic-to-hydrophilic'],
    ['surface-hydrophobic-to-hydrophobic', 'surface-hydrophobic-to-hydrophilic'],
    ['surface-hydrophilic-to-hydrophobic', 'surface-hydrophilic-to-hydrophilic'],
    ['core-hydrophobic-to-hydrophobic', 'core-hydrophobic-to-hydrophilic'],
    ['core-hydrophilic-to-hydrophobic', 'core-hydrophilic-to-hydrophilic'],
    ['hydrophobic-to-hydrophobic', 'hydrophobic-to-hydrophilic'],
    ['hydrophilic-to-hydrophobic', 'hydrophilic-to-hydrophilic'],
]:
    
    print(strata)

    for with_noise in [True]: # , False]:

        noise_proteinmpnn = '030' if with_noise else '002'
        noise_hermes = '050' if with_noise else '000'

        models = [f'proteinmpnn_v_48_{noise_proteinmpnn}', f'hermes_py_{noise_hermes}', f'hermes_py_{noise_hermes}__relaxed_nrep1_ens1_nowt_side12_bb0', f'hermes_py_{noise_hermes}_ft_casp12_perc0p5_relaxed_pred']

        models += [f'hermes_py_{noise_hermes}_untrained_ft_cdna117k_ddg_st', f'hermes_py_{noise_hermes}_ft_cdna117k_ddg_st']

        model_to_stratum_to_metrics = {}

        for model in models:

            curr_results = get_model_json_results(model, stratified=True)

            model_to_stratum_to_metrics[model] = {}

            for stratum in strata:

                model_to_stratum_to_metrics[model][stratum] = {
                    "pearsonr": -curr_results[stratum]['pearson'][0],
                    "spearmanr": -curr_results[stratum]['spearman'][0],
                    "accuracy": curr_results[stratum]['accuracy'],
                    "recall": curr_results[stratum]['recall'],
                    "precision": curr_results[stratum]['precision'],
                    "auroc": curr_results[stratum]['auroc'],
                    "f1-score": curr_results[stratum]['f1-score'],
                    "prop_stabilizing": curr_results[stratum]['num_stabilizing'] / curr_results[stratum]['count'] if curr_results[stratum]['count'] > 0 else 0
                }

        make_radial_plot(
            strata,
            models,
            model_to_stratum_to_metrics,
            metrics,
            f'plots/t2837_radial_plots_{strata[0]}_vs_{strata[1]}__noise={with_noise}.png',
            ncols = 3,
            show_worst = True,
            show_best = True,
            colsize = 6.5,
            rowsize = 6.0,
            fontsize = 20,
        )
        
