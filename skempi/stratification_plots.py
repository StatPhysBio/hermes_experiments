

import os
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'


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


color_list_2 = plt.get_cmap('tab20b').colors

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

    'hermes_py_000_untrained_ft_cdna117k_ddg_st': brown_light,
    'hermes_py_050_untrained_ft_cdna117k_ddg_st': brown,
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,

    'hermes_py_000_ft_skempi_easy': color_list_2[7],
    'hermes_py_050_ft_skempi_easy': color_list_2[4],
    'hermes_py_000_ft_skempi_medium': color_list_2[11],
    'hermes_py_050_ft_skempi_medium': color_list_2[8],
    'hermes_py_000_ft_skempi_hard': color_list_2[15],
    'hermes_py_050_ft_skempi_hard': color_list_2[12],
}


LOCATION_COLORS = {
    "INT": "#2B8206",   # green
    "SUR": "#3a24b6",   # blue/purple
    "RIM": "#49c29f",   # cyan
    "SUP": "#c1cf01",   # yellow-green
    "COR": "#b27e00",   # orange
}

LOC_TO_PRETTY_NAME = {
    "INT": "Interior",
    "SUR": "Surface",
    "RIM": "Rim",
    "SUP": "Support",
    "COR": "Core",
}


def plot_correlations(data_overall, data_per_structure, ax, show_xlabels=True, show_ylabel=True):
    """
    Plot Pr and Sr correlations as horizontal lines for each mutation_location,
    with overall and per-structure groups side by side.

    Parameters
    ----------
    data_overall : dict
        "Overall" correlations keyed by mutation_location.
    data_per_structure : dict
        "Per-structure" correlations keyed by mutation_location.
    ax : matplotlib.axes.Axes
    """
    metrics = ["Pr", "Sr"]
    groups = [("Per-structure", data_per_structure), ("Overall", data_overall)]
    group_width = 1.0      # width allocated to each group
    gap = 0.6              # gap between Sr of one group and Pr of the next
    metric_spacing = 0.8   # spacing between Pr and Sr within a group
    fontsize = 16

    # Compute x positions: [Overall_Pr, Overall_Sr, Per-struct_Pr, Per-struct_Sr]
    x_positions = []  # list of (group_label, metric, x)
    x = 0.0
    tick_positions = []
    tick_labels = []
    group_centers = []

    for gi, (group_name, _) in enumerate(groups):
        group_xs = []
        for mi, metric in enumerate(metrics):
            x_positions.append((group_name, metric, x))
            tick_positions.append(x)
            tick_labels.append(metric)
            group_xs.append(x)
            if mi < len(metrics) - 1:
                x += metric_spacing
        group_centers.append(np.mean(group_xs))
        x += metric_spacing + gap  # advance past gap for next group

    # Plot horizontal lines
    half_width = 0.35
    for gi, (group_name, data) in enumerate(groups):
        for key, vals in data.items():
            loc = key.split("mutation_location=")[-1]
            color = LOCATION_COLORS.get(loc, "gray")

            for mi, metric in enumerate(metrics):
                xc = x_positions[gi * len(metrics) + mi][2]
                y = vals[metric]
                ax.hlines(-y, xc - half_width, xc + half_width,
                          colors=color, linewidths=3, alpha=0.8) # NOTE: flip sign of correlation

    # horizontal grid
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.axhline(0, color='black', linewidth=1, ls='--')

    # Axis formatting
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    if show_ylabel:
        ax.set_ylabel("Correlation value", fontsize=fontsize)
    ax.set_xlim(x_positions[0][2] - 0.6, x_positions[-1][2] + 0.6)
    ax.tick_params(labelsize=fontsize)

    # Group labels below the tick labels
    if show_xlabels:
        for center, (group_name, _) in zip(group_centers, groups):
            ax.text(center, -0.2, group_name,
                    ha="center", va="top", fontsize=fontsize, fontweight="bold",
                    transform=ax.get_xaxis_transform())


def make_correlation_legend(target_ax_or_fig, **legend_kwargs):
    handles = [Line2D([0], [0], color=c, lw=4, label=LOC_TO_PRETTY_NAME[loc]) for loc, c in LOCATION_COLORS.items()]
    target_ax_or_fig.legend(handles=handles, **legend_kwargs)



def get_json_for_model(model):

    HERMES_MODELS = 'hermes_bp_000 hermes_bp_000_ft_cdna117k_ddg_st hermes_bp_000_ft_ros_ddg_st hermes_bp_050 hermes_bp_050_ft_cdna117k_ddg_st hermes_bp_050_ft_ros_ddg_st hermes_py_000 hermes_py_000_ft_cdna117k_ddg_st hermes_py_000_ft_ros_ddg_st hermes_py_000_untrained_ft_cdna117k_ddg_st hermes_py_050 hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_ros_ddg_st hermes_py_050_untrained_ft_cdna117k_ddg_st hermes_py_000_ft_esmfold_cdna117k_ddg_st hermes_py_050_ft_esmfold_cdna117k_ddg_st hermes_bp_000_ft_esmfold_cdna117k_ddg_st hermes_bp_050_ft_esmfold_cdna117k_ddg_st hermes_py_000_untrained_small_ft_cdna117k_ddg_st hermes_py_050_untrained_small_ft_cdna117k_ddg_st'.split()
    HERMES_MODELS += 'hermes_bp_000_ft_cdna117k_relaxed_pred hermes_bp_050_ft_cdna117k_relaxed_pred hermes_py_000_ft_cdna117k_relaxed_pred hermes_py_050_ft_cdna117k_relaxed_pred'.split()
    HERMES_MODELS += 'hermes_py_000_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_casp12_perc0p5_relaxed_pred'.split()
    HERMES_MODELS += 'hermes_py_000_ft_mega_thermompnn_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st hermes_py_000_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st hermes_py_050_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st'.split()
    HERMES_MODELS += 'hermes_py_000_untrained_ft_mega_thermompnn_ddg_st hermes_py_000_untrained_small_ft_mega_thermompnn_ddg_st hermes_py_050_untrained_ft_mega_thermompnn_ddg_st hermes_py_050_untrained_small_ft_mega_thermompnn_ddg_st'.split()
    HERMES_MODELS += 'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0 hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0'.split()

    HERMES_MODELS_SUP_SKEMPI = 'hermes_bp_000_ft_skempi_hard hermes_bp_050_ft_skempi_hard hermes_py_000_ft_skempi_hard hermes_py_050_ft_skempi_hard hermes_bp_000_ft_skempi_medium hermes_bp_050_ft_skempi_medium hermes_py_000_ft_skempi_medium hermes_py_050_ft_skempi_medium hermes_bp_000_ft_skempi_easy hermes_bp_050_ft_skempi_easy hermes_py_000_ft_skempi_easy hermes_py_050_ft_skempi_easy hermes_bp_000_ft_skempi_easy_cv5_seed43 hermes_bp_050_ft_skempi_easy_cv5_seed43 hermes_py_000_ft_skempi_easy_cv5_seed43 hermes_py_050_ft_skempi_easy_cv5_seed43'.split()

    PROTEINMPNN_MODELS = ['proteinmpnn_v_48_002', 'proteinmpnn_v_48_020', 'proteinmpnn_v_48_030']

    system_name = 'skempi_v2_cleaned_NO_1KBH'

    if model in HERMES_MODELS:
        with open(f'results/{model}/{system_name}-{model}-use_mt_structure=0-correlations.json', 'r') as f:
            correlations = json.load(f)
    elif model in PROTEINMPNN_MODELS:
        with open(f'results/{model}/{system_name}-num_seq_per_target=10-use_mt_structure=0-correlations.json', 'r') as f:
            correlations = json.load(f)
    elif model in HERMES_MODELS_SUP_SKEMPI:
        sup_split = model.split('_')[-1]
        with open(f'supervised_models/{sup_split}/results/{model}/test_targets-{model}-use_mt_structure=0-correlations.json', 'r') as f:
            correlations = json.load(f)
    else:
        print('Could not find json file of results for ', model)
    
    return correlations




MODEL_TO_PRETTY_NAME = {

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ cDNA117k',

    'hermes_py_000_untrained_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.00'+ '\n+ cDNA117k',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',

    'hermes_py_050_untrained_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50'+ '\n+ cDNA117k',

    'hermes_py_000_ft_skempi_easy': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ SKEMPI Easy',
    'hermes_py_050_ft_skempi_easy': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ SKEMPI Easy',
    'hermes_py_000_ft_skempi_medium': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ SKEMPI Medium',
    'hermes_py_050_ft_skempi_medium': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ SKEMPI Medium',
    'hermes_py_000_ft_skempi_hard': r'HERMES-$\mathit{fixed}$ 0.00'+'\n+ SKEMPI Difficult',
    'hermes_py_050_ft_skempi_hard': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ SKEMPI Difficult',
}


RADAR_METRICS = ['pearsonr', 'spearmanr', 'accuracy', 'auroc', 'precision', 'recall', 'f1-score']
_RADAR_JSON_KEYS = ['Pr', 'Sr', 'accuracy', 'auroc', 'precision', 'recall', 'f1']

def get_radar_values(correlations):
    sm = correlations['Overall']['single_point_mutations']
    vals = []
    for key in _RADAR_JSON_KEYS:
        v = sm[key]
        if key in ('Sr', 'Pr'):
            v = abs(v)
        vals.append(v)
    return vals


def get_radar_values_for_location(correlations, loc):
    key = f'single_point_mutations-mutation_location={loc}'
    sm = correlations['Overall'][key]
    vals = []
    for jkey in _RADAR_JSON_KEYS:
        v = sm[jkey]
        if jkey in ('Sr', 'Pr'):
            v = abs(v)
        vals.append(v)
    return vals


def _draw_radar_on_ax(ax, metrics, series, fontsize=20, show_best=True, show_worst=True):
    """
    Core radar drawing routine mirroring make_radial_plot style.

    series : list of (values, color, marker, label)
    """
    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    angles += angles[1] / 2
    angles = angles.tolist()
    angles_closed = angles + angles[:1]

    for vals, color, marker, label in series:
        vals_closed = list(vals) + [vals[0]]
        ax.plot(angles_closed, vals_closed, marker=marker, ms=10, color=color,
                label=label, linewidth=2, alpha=0.75)
        ax.fill(angles_closed, vals_closed, alpha=0.075, color=color)

    ax.set_yticklabels([])
    ax.set_ylim(0, 0.85)
    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=fontsize)

    for lbl, angle in zip(ax.get_xticklabels(), angles):
        x_deg = np.degrees(angle)
        lbl.set_horizontalalignment('left' if (x_deg <= 90 or x_deg >= 270) else 'right')
        lbl.set_rotation(x_deg)
        lbl.set_rotation_mode('anchor')
        lbl.set_fontsize(fontsize - 1)

    shift = 0.12
    all_vals = [s[0] for s in series]
    all_colors = [s[1] for s in series]
    for mi, angle in enumerate(angles):
        metric_vals = [v[mi] for v in all_vals]
        if show_best:
            best_idx = int(np.argmax(metric_vals))
            ax.text(angle - shift, metric_vals[best_idx] + shift,
                    f'{metric_vals[best_idx]:.2f}', ha='center', va='center',
                    fontsize=fontsize - 1, color=all_colors[best_idx])
        if show_worst:
            worst_idx = int(np.argmin(metric_vals))
            ax.text(angle, max(0, metric_vals[worst_idx] - shift),
                    f'{metric_vals[worst_idx]:.2f}', ha='center', va='center',
                    fontsize=fontsize - 4, color=all_colors[worst_idx])


def plot_radar_by_location(model, ax, title=None, fontsize=20,
                           show_best=True, show_worst=True):
    correlations = get_json_for_model(model)
    series = [
        (get_radar_values_for_location(correlations, loc),
         LOCATION_COLORS[loc], 'o', pretty)
        for loc, pretty in LOC_TO_PRETTY_NAME.items()
    ]
    _draw_radar_on_ax(ax, RADAR_METRICS, series, fontsize=fontsize,
                      show_best=show_best, show_worst=show_worst)
    if title:
        ax.set_title(title, fontsize=fontsize+3, pad=18)


def plot_cor_vs_noncor_scatter(models, output_stem='skempi_cor_vs_noncor_scatter',
                               metric='Sr', fontsize=16):
    """
    Scatter plot of overall correlation for Core vs non-Core single-point mutations.

    x-axis : overall correlation (abs value) for the given metric.
    y-axis : models (one row per model).
    Each model gets two markers: Core ('P') and non-Core ('D').
    """
    cor_key = 'single_point_mutations-mutation_location=COR'
    noncor_key = 'single_point_mutations-mutation_location=non-COR'

    n = len(models)
    y_positions = np.arange(n)[::-1]  # first model on top

    columns = [('Overall', 'Overall Spearman correlation'),
               ('Per-Structure', 'Per-Structure Spearman correlation')]

    _, axs = plt.subplots(1, len(columns), figsize=(13.5, 0.42 * n + 1.5),
                          sharex=True, sharey=True)

    for ax, (comp, xlabel) in zip(axs, columns):
        for model, y in zip(models, y_positions):
            correlations = get_json_for_model(model)
            color = MODEL_TO_COLOR.get(model, 'black')

            cor_val = -correlations[comp][cor_key][metric]
            noncor_val = -correlations[comp][noncor_key][metric]

            ax.scatter(cor_val, y, marker='P', s=180, color=color, zorder=3)
            ax.scatter(noncor_val, y, marker='D', s=100, color=color, zorder=3)

        ax.set_xlabel(xlabel, fontsize=fontsize+1)
        # ax.set_title(comp, fontsize=fontsize+2)
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        ax.grid(axis='y', linestyle='-', alpha=0.7)
        ax.tick_params(axis='x', labelsize=fontsize)

    axs[0].set_yticks(y_positions)
    axs[0].set_yticklabels([MODEL_TO_PRETTY_NAME.get(m, m).replace('\n', ' ') for m in models], fontsize=fontsize)

    legend_handles = [
        Line2D([0], [0], marker='P', color='gray', linestyle='None', ms=11, label='Core'),
        Line2D([0], [0], marker='D', color='gray', linestyle='None', ms=8, label='non-Core'),
    ]
    axs[-1].legend(handles=legend_handles, loc='best', fontsize=fontsize, frameon=True)

    plt.tight_layout()
    plt.savefig(f'{output_stem}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_stem}.pdf', dpi=300, bbox_inches='tight')
    plt.close()


def plot_radar(models, labels, colors, output_stem='skempi_radar', fontsize=20,
               show_best=True, show_worst=True):
    series = [
        (get_radar_values(get_json_for_model(m)), c, 'o', lbl)
        for m, lbl, c in zip(models, labels, colors)
    ]
    _, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    _draw_radar_on_ax(ax, RADAR_METRICS, series, fontsize=fontsize,
                      show_best=show_best, show_worst=show_worst)
    handles = [Line2D([0], [0], marker='o', ms=10, color=c, lw=2, label=lbl)
               for lbl, c in zip(labels, colors)]
    ax.legend(handles=handles, loc='upper center', fontsize=fontsize,
              bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
    plt.tight_layout()
    plt.savefig(f'{output_stem}.png', bbox_inches='tight')
    plt.savefig(f'{output_stem}.pdf', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':

    models_to_plot = [
        'hermes_py_000',
        'hermes_py_050',
        'hermes_py_000_ft_casp12_perc0p5_relaxed_pred',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'proteinmpnn_v_48_002',
        'proteinmpnn_v_48_030',
        'hermes_py_000_untrained_ft_cdna117k_ddg_st',
        'hermes_py_050_untrained_ft_cdna117k_ddg_st',
        'hermes_py_000_ft_cdna117k_ddg_st',
        'hermes_py_050_ft_cdna117k_ddg_st',
        'hermes_py_000_ft_skempi_easy',
        'hermes_py_050_ft_skempi_easy',
        'hermes_py_000_ft_skempi_medium',
        'hermes_py_050_ft_skempi_medium',
        'hermes_py_000_ft_skempi_hard',
        'hermes_py_050_ft_skempi_hard',
    ]

    ncols = 4
    nrows = int(np.ceil(len(models_to_plot) / ncols))
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(3.5*ncols, 2.8*nrows), sharex=True, sharey=True)
    axs = axs.flatten()

    for i, model in enumerate(models_to_plot):
        
        correlations = get_json_for_model(model)

        data_overall = {}
        data_per_structure = {}

        for key in correlations['Overall']:
            if 'mutation_location=' in key:
                data_overall[key] = correlations['Overall'][key]
                data_per_structure[key] = correlations['Per-Structure'][key]

        plot_correlations(data_overall, data_per_structure, axs[i], show_xlabels=(i >= (nrows-1)*ncols), show_ylabel=(i % ncols == 0))

        axs[i].set_title(MODEL_TO_PRETTY_NAME.get(model, model), fontsize=17)

    # Create a single legend for mutation_location colors
    make_correlation_legend(fig, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=17)
    plt.tight_layout()
    plt.savefig('skempi_stratification_correlations.png', dpi=300, bbox_inches='tight')
    plt.savefig('skempi_stratification_correlations.pdf', dpi=300, bbox_inches='tight')
    plt.close()


    ## plot number of mutations and of structures

    fontsize = 18

    ncols = 2
    nrows = 2
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4*ncols, 3.5*nrows), sharex=True)
    
    correlations = get_json_for_model(model)

    for row, mut_or_struct in enumerate(['num', 'num_struc']):
        ylim_top = 0
        for col, comp in enumerate(['Overall', 'Per-Structure']):
            values = []
            for loc in LOC_TO_PRETTY_NAME.keys():
                values.append(correlations[comp][f'single_point_mutations-mutation_location={loc}'][mut_or_struct])

            ax = axs[row, col]
            ax.bar(x=range(len(values)), height=values, color=[LOCATION_COLORS[loc] for loc in LOC_TO_PRETTY_NAME.keys()])

            ax.grid(axis='y', linestyle='--', alpha=0.7)

            if row == 0:
                ax.set_title(comp, fontsize=fontsize+1)
            if col == 0:
                if mut_or_struct == 'num':
                    ax.set_ylabel('Number of mutations', fontsize=fontsize)
                else:
                    ax.set_ylabel('Number of structures', fontsize=fontsize)
            
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels([LOC_TO_PRETTY_NAME[loc] for loc in LOC_TO_PRETTY_NAME.keys()], rotation=60)
            
            ax.tick_params(axis='x', labelsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize-2)

            ylim_top = max(ylim_top, max(values))
        
        for col in range(ncols):
            axs[row, col].set_ylim(0, ylim_top * 1.1)
            if col != 0:
                axs[row, col].set_yticklabels([])
    
    plt.tight_layout()
    plt.savefig('skempi_stratification_num_muts_and_num_structs.png', dpi=300, bbox_inches='tight')
    plt.savefig('skempi_stratification_num_muts_and_num_structs.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    ## Core vs non-Core scatter
    plot_cor_vs_noncor_scatter(
        models=[
            'hermes_py_000',
            'hermes_py_050',
            'hermes_py_000_ft_casp12_perc0p5_relaxed_pred',
            'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
            'proteinmpnn_v_48_002',
            'proteinmpnn_v_48_030',
            'hermes_py_000_untrained_ft_cdna117k_ddg_st',
            'hermes_py_050_untrained_ft_cdna117k_ddg_st',
            'hermes_py_000_ft_cdna117k_ddg_st',
            'hermes_py_050_ft_cdna117k_ddg_st',
            'hermes_py_000_ft_skempi_easy',
            'hermes_py_050_ft_skempi_easy',
            'hermes_py_000_ft_skempi_medium',
            'hermes_py_050_ft_skempi_medium',
            'hermes_py_000_ft_skempi_hard',
            'hermes_py_050_ft_skempi_hard',
        ],
        output_stem='skempi_cor_vs_noncor_scatter',
    )

    ## radar plot
    models_to_plot = ['hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030']
    plot_radar(
        models=models_to_plot,
        labels=[r'HERMES-$\mathit{fixed}$', r'HERMES-$\mathit{amortized}$', r'ProteinMPNN'],
        colors=[MODEL_TO_COLOR[model] for model in models_to_plot],
        output_stem='skempi_radar_fixed_vs_amortized_050',
        show_best=True,
        show_worst=False,
    )

    ## per-location radar plots: one subplot per model
    radar_models = [
        ('hermes_py_050',                              r'HERMES-$\mathit{fixed}$'),
        ('hermes_py_050_ft_casp12_perc0p5_relaxed_pred', r'HERMES-$\mathit{amortized}$'),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5),
                            subplot_kw=dict(polar=True))
    for ax, (model, title) in zip(axs, radar_models):
        plot_radar_by_location(model, ax, title=title, show_best=True, show_worst=False)

    handles = [Line2D([0], [0], marker='o', ms=10, color=LOCATION_COLORS[loc],
                      lw=2, label=LOC_TO_PRETTY_NAME[loc])
               for loc in LOC_TO_PRETTY_NAME]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.04),
               ncol=5, fontsize=19, frameon=False)
    plt.tight_layout()
    plt.savefig('skempi_radar_by_location_050.png', bbox_inches='tight')
    plt.savefig('skempi_radar_by_location_050.pdf', bbox_inches='tight')
    plt.close()
