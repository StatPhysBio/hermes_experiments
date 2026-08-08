
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy import stats

# make matplotlib compatible with illustrator
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

PLOTS_DIR = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

ANTIGENS = ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']

# MODELS = ['rosetta', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']
MODELS = ['rosetta', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']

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
    'thermompnn': brown,

    'proteinmpnn_v_48_030': gray,

    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_cdna117k_ddg_st': purple,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,

    'rosetta': orange,
}

MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN\n(+ Megascale)',

    'proteinmpnn_v_48_030': 'ProteinMPNN\n0.30',

    'hermes_py_050': 'HERMES\n'+r'-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES\n'+r'-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES\n'+r'-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES\n'+r'-$\mathit{fixed}$ 0.50'+'\n+ Megascale',

    'rosetta': 'Rosetta',
}

MODEL_TO_PRETTY_NAME_LESS_LINES = {
    'thermompnn': 'ThermoMPNN\n(+ Megascale)',

    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_050': 'HERMES'+r'-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES'+r'-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+'\n+ Megascale',

    'rosetta': 'Rosetta',
}

ANTIGEN_TO_PRETTY_NAME = {
    'rsv_f': 'RSV-F'+'\n'+'pre-f. 4JHW'+'\n'+'post-f. 3RRR',
    'ha': 'HA'+'\n'+'pre-f. n7VDF'+'\n'+'post-f. N/A',
    'hmpv_f': 'hMPV-F'+'\n'+'pre-f. 5WB0'+'\n'+'post-f. 5L1X',
    'denv_e': 'DENV-E'+'\n'+'pre-f. 1OAN'+'\n'+'post-f. 1OK8',
    'sars_cov_2': 'SARS-Cov-2'+'\n'+'pre-f. 6VSB'+'\n'+'post-f. 8FDW',
}

special_cases = gray
hydrophobic = orange
polar = purple
positive = red
negative = blue

AA_TYPE_TO_COLOR = {
    'special cases': special_cases,
    'hydrophobic': hydrophobic,
    'polar uncharged': polar,
    'pos. charged': positive,
    'neg. charged': negative
}

AA_TO_AA_TYPE = {
    # special cases
    'G': 'special cases',
    'P': 'special cases',
    'C': 'special cases',
    # hydrophobic
    'A': 'hydrophobic',
    'V': 'hydrophobic',
    'I': 'hydrophobic',
    'L': 'hydrophobic',
    'M': 'hydrophobic',
    'F': 'hydrophobic',
    'Y': 'hydrophobic',
    'W': 'hydrophobic',
    # polar, not charged
    'S': 'polar unch.',
    'T': 'polar unch.',
    'N': 'polar unch.',
    'Q': 'polar unch.',
    # positively charged
    'R': 'positive ch.',
    'H': 'positive ch.',
    'K': 'positive ch.',
    # negatively charged
    'D': 'negative ch.',
    'E': 'negative ch.',
}

AA_TO_COLOR = {
    # special cases
    'G': special_cases,
    'P': special_cases,
    'C': special_cases,
    # hydrophobic
    'A': hydrophobic,
    'V': hydrophobic,
    'I': hydrophobic,
    'L': hydrophobic,
    'M': hydrophobic,
    'F': hydrophobic,
    'Y': hydrophobic,
    'W': hydrophobic,
    # polar, not charged
    'S': polar,
    'T': polar,
    'N': polar,
    'Q': polar,
    # positively charged
    'R': positive,
    'H': positive,
    'K': positive,
    # negatively charged
    'D': negative,
    'E': negative,
}

def shifted_color_map(cmap, start=0, midpoint=0.5, stop=1.0, name='shiftedcmap'):
    """
    Adjusts a colormap to shift its center, useful when data ranges from negative to positive values.

    Parameters:
        cmap (Colormap): Matplotlib colormap to modify.
        start (float): Lower bound of the colormap range (default: 0.0).
        midpoint (float): New center for the colormap (default: 0.5).
        stop (float): Upper bound of the colormap range (default: 1.0).
        name (str): Name of the new colormap.

    Returns:
        Colormap: Adjusted colormap.

    
    Reference
    ---------
    shiftedColorMap function from https://gist.github.com/phobson/7916777, 
    authored by phobson.
    """
    cdict = {'red': [], 'green': [], 'blue': [], 'alpha': []}
    
    reg_index = np.linspace(start, stop, 257)
    shift_index = np.hstack([
        np.linspace(0.0, midpoint, 128, endpoint=False),
        np.linspace(midpoint, 1.0, 129, endpoint=True)
    ])
    
    for ri, si in zip(reg_index, shift_index):
        r, g, b, a = cmap(ri)
        cdict['red'].append((si, r, r))
        cdict['green'].append((si, g, g))
        cdict['blue'].append((si, b, b))
        cdict['alpha'].append((si, a, a))
    
    new_cmap = matplotlib.colors.LinearSegmentedColormap(name, cdict)
    matplotlib.colormaps.unregister(name)
    matplotlib.colormaps.register(cmap=new_cmap)
    return new_cmap


def mutation_label_to_pretty_name(label):
    if label == 'Uncleaved Prefusion-Closed' or label == "Prol":
        return 'Uncl.'
    elif label == 'Universal-HA':
        return 'Univ.-HA'
    elif label == 'MPV-2cREKR':
        return 'MPV-2c.'
    else:
        return label


def rank_mt_to_marker_size(rank_mt, base_marker_size):
    if rank_mt <= 3:
        return 185
    elif rank_mt <= 6:
        return 90
    else:
        return base_marker_size

def perc_bucket_to_marker_size(perc_bucket, base_marker_size):
    if perc_bucket in {'≥ 99th', '97.5th - 99th', '95th - 97.5th'}:
        return 150
    elif perc_bucket in {'90th - 95th', '85th - 90th', '80th - 85th'}:
        return 85
    else:
        return base_marker_size



def make_ranks_figure_with_models_separate(antigen_to_mutation_to_model_to_results, use_perc_bucket):

    fontsize = 15

    mutation_label_scale = 0.5

    base_marker_size = 35
    
    num_antigens = len(antigen_to_mutation_to_model_to_results)

    num_mutations_per_antigen = []
    for antigen in antigen_to_mutation_to_model_to_results:
        mutations_in_order, mutation_label_idxs, _, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order) + (len(set(mutation_label_idxs)) - 1) * mutation_label_scale)
    

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*2.5, sum(num_mutations_per_antigen)*0.32), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):

        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results, _ = antigen_to_mutation_to_model_to_results[antigen]

        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            y_locations = np.arange(len(mutations_in_order)) + np.array(mutation_label_idxs) * mutation_label_scale

            for i_mut, mutation in enumerate(mutations_in_order):
                result = mutation_to_model_to_results[mutation][model]
                rank_mt = result['rank_mt']
                rank_wt = result['rank_wt']
                # blosum_rank_mt = mutation_to_model_to_results[mutation]['blosum62']['rank_mt']

                ax.scatter(rank_mt, y_locations[i_mut],
                        color=MODEL_TO_COLOR[model],
                        marker='<' if rank_mt < rank_wt else '>',
                        # marker='o',
                        s=rank_mt_to_marker_size(rank_mt, base_marker_size) if not use_perc_bucket or model == 'rosetta' else perc_bucket_to_marker_size(result['perc_bucket'], base_marker_size))

                ax.scatter(rank_wt, y_locations[i_mut],
                        color=MODEL_TO_COLOR[model],
                        marker='o',
                        facecolor='white', # empty marker
                        s=base_marker_size)

                # ax.scatter(blosum_rank_mt, y_locations[i_mut],
                #         color='black',
                #         marker='x',
                #         s=base_marker_size)

                # ax.scatter((rank_wt + rank_mt)/2, y_locations[i_mut],
                #         color=MODEL_TO_COLOR[model],
                #         marker='<' if rank_mt < rank_wt else '>',
                #         s=base_marker_size+20)
                
                # draw_horizontal_edge_line(ax, rank_wt, base_marker_size, rank_mt, base_marker_size, y_locations[i_mut], color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)
                ax.plot([rank_wt, rank_mt], [y_locations[i_mut]]*2, color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)

                # put asterisks on some of the rosetta mutations...
                if model == 'rosetta' and (antigen == 'denv_e' or (antigen == 'hmpv_f' and i_mut < 9)):
                    y_offset = 0.1  # adjust depending on your y-axis scale
                    x_middle = (rank_wt + rank_mt) / 2
                    ax.text(x_middle, y_locations[i_mut] - y_offset, r"$\dagger$", 
                            ha='center', va='center', fontsize=12, color='black', zorder=5)

                # also draw faint horizontal lines behind the points for clarity
                ax.plot([0, 21],
                        [y_locations[i_mut]]*2,
                        color='lightgray',
                        linewidth=0.5,
                        zorder=-1)
            
            edge_offset = 0.5
            ax.set_ylim(min(y_locations) - edge_offset, max(y_locations) + edge_offset)
            if i_model == 0:
                ax.set_yticks(y_locations)
                ax.set_yticklabels(mutations_in_order, fontsize=fontsize)
            else:
                ax.set_yticks([])

            ax.set_xlim(0, 21)
            if i_antigen == num_antigens - 1:
                ax.set_xticks([1, 5, 10, 15, 20])
                # ax.set_xlabel('Mutation Rank', fontsize=fontsize)
                ax.tick_params(axis='x', labelsize=fontsize-2)
            else:
                ax.xaxis.set_tick_params(length=0)
            
            if i_antigen == 0:
                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=fontsize)

            # # eliminate the tick thingy on the y-axis ticks
            # ax.yaxis.set_tick_params(length=0)
            
            ax.invert_yaxis()
    
    plt.tight_layout()

    left = 0.28
    right = 0.98
    top = 0.93
    bottom = 0.095
    
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    fig.text(left + (right-left)/2, 0.055, 'amino-acid rank $r$', va='center', ha='center', fontsize=fontsize+2)

    for i, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        # axs[i, 0] gives the first column of the i-th row
        ax = axs[i, 0]

        pos = ax.get_position()

        # antigen name
        y_center = pos.y0 + pos.height / 2
        fig.text(0.07, y_center, ANTIGEN_TO_PRETTY_NAME[antigen], va='center', ha='center', fontsize=fontsize+2)
    
        # mutation labels
        _, _, labels_in_order, _ = antigen_to_mutation_to_model_to_results[antigen]
        labels_in_order = labels_in_order[::-1]
        labels_in_order_unique = []
        for label in labels_in_order:
            if label not in labels_in_order_unique:
                labels_in_order_unique.append(label)
        mutation_label_idxs = np.concatenate([[i]*np.sum(np.array(labels_in_order) == label) for i, label in enumerate(labels_in_order_unique)])
        
        num_mutations = len(labels_in_order)

        y0 = pos.y0
        for i_label, label in enumerate(labels_in_order_unique):
            num_mutations_of_label = np.sum(np.array(mutation_label_idxs) == i_label)
            label_height = pos.height * (num_mutations_of_label / num_mutations)
            y_label = y0 + label_height / 2
            fig.text(0.19, y_label, mutation_label_to_pretty_name(label), va='center', ha='center', fontsize=fontsize)
            y0 += label_height
    
    # --- Labels ---
    labels = [
        r"$r_{\text{wt}}$",
        r"$r_{\text{mt}}$ ≤ 3",
        r"3 < $r_{\text{mt}}$ ≤ 6",
        r"$r_{\text{mt}}$ > 6"
    ]

    # --- Define paired triangle handles ---
    pair1 = (
        Line2D([], [], marker='<', markersize=13, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=13, color='black', linestyle='None')
    )
    pair2 = (
        Line2D([], [], marker='<', markersize=10, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=10, color='black', linestyle='None')
    )
    pair3 = (
        Line2D([], [], marker='<', markersize=6, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=6, color='black', linestyle='None')
    )

    # --- Combine all handles ---
    custom_handles = [
        Line2D([], [], marker='o', markersize=7, color='black', markerfacecolor='none', linestyle='None'),  # WT rank
        pair1,  # MT rank ≤ 3
        pair2,  # 3 < MT rank ≤ 6
        pair3   # MT rank > 6
    ]
    
    fig.legend(
        custom_handles,
        labels,
        handler_map={tuple: HandlerTuple(ndivide=None)},  # This tells matplotlib to keep pairs together
        frameon=True,
        handletextpad=1,
        loc='center',
        bbox_to_anchor=(0.66, 0.02),
        fontsize=14,
        ncols=4,
    )
        
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__use_perc_bucket={use_perc_bucket}.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__use_perc_bucket={use_perc_bucket}.pdf', dpi=300)
    plt.close()



def make_ranks_figure_with_models_separate_postfusion(antigen_to_mutation_to_model_to_results, use_perc_bucket):

    fontsize = 15

    mutation_label_scale = 0.7

    base_marker_size = 35
    
    num_antigens = len(antigen_to_mutation_to_model_to_results)

    num_mutations_per_antigen = []
    for antigen in antigen_to_mutation_to_model_to_results:
        mutations_in_order, mutation_label_idxs, _, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order) + (len(set(mutation_label_idxs)) - 1) * mutation_label_scale)
    

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*2.5, sum(num_mutations_per_antigen)*0.45), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):

        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results, mutation_to_model_to_results_postfusion = antigen_to_mutation_to_model_to_results[antigen]

        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            def range_double_with_space(n):
                indices = []
                index = 0
                for _ in range(n):
                    indices.append(index)
                    index += 1
                    indices.append(index)
                    index += 1.35
                return np.array(indices)

            def double_itemwise(alist):
                newlist = []
                for elem in alist:
                    newlist.append(elem)
                    newlist.append(elem)
                return newlist

            y_locations = range_double_with_space(len(mutations_in_order)) + np.array(double_itemwise(mutation_label_idxs)) * mutation_label_scale

            for i_mut, mutation in enumerate(mutations_in_order):

                i_mut_pre = i_mut*2
                i_mut_post = i_mut*2+1
                result = mutation_to_model_to_results[mutation][model]

                result_postfusion = mutation_to_model_to_results_postfusion[mutation][model]   

                rank_mt = result['rank_mt']
                rank_wt = result['rank_wt']
                # blosum_rank_mt = mutation_to_model_to_results[mutation]['blosum62']['rank_mt']

                ax.scatter(rank_mt, y_locations[i_mut_pre],
                        color=MODEL_TO_COLOR[model],
                        marker='<' if rank_mt < rank_wt else '>',
                        # marker='o',
                        s=rank_mt_to_marker_size(rank_mt, base_marker_size) if not use_perc_bucket or model == 'rosetta' else perc_bucket_to_marker_size(result['perc_bucket'], base_marker_size))

                ax.scatter(rank_wt, y_locations[i_mut_pre],
                        color=MODEL_TO_COLOR[model],
                        marker='o',
                        facecolor='white', # empty marker
                        s=base_marker_size)

                # ax.scatter(blosum_rank_mt, y_locations[i_mut],
                #         color='black',
                #         marker='x',
                #         s=base_marker_size)

                # ax.scatter((rank_wt + rank_mt)/2, y_locations[i_mut],
                #         color=MODEL_TO_COLOR[model],
                #         marker='<' if rank_mt < rank_wt else '>',
                #         s=base_marker_size+20)
                
                # draw_horizontal_edge_line(ax, rank_wt, base_marker_size, rank_mt, base_marker_size, y_locations[i_mut], color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)
                ax.plot([rank_wt, rank_mt], [y_locations[i_mut_pre]]*2, color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)

                # put asterisks on some of the rosetta mutations...
                if model == 'rosetta' and (antigen == 'denv_e' or (antigen == 'hmpv_f' and i_mut < 9)):
                    y_offset = 0.1  # adjust depending on your y-axis scale
                    x_middle = (rank_wt + rank_mt) / 2
                    ax.text(x_middle, y_locations[i_mut_pre] - y_offset, r"$\dagger$", 
                            ha='center', va='center', fontsize=12, color='black', zorder=5)

                # also draw faint horizontal lines behind the points for clarity
                ax.plot([0, 21],
                        [y_locations[i_mut_pre]]*2,
                        color='lightgray',
                        linewidth=0.5,
                        zorder=-1)
                
                if result_postfusion is not None:

                    def lighten(r, g, b, factor=0.5):
                        """Lighten an RGB color (0-1 floats) by blending toward white."""
                        return (
                            r + (1 - r) * factor,
                            g + (1 - g) * factor,
                            b + (1 - b) * factor,
                        )

                    rank_mt = result_postfusion['rank_mt']
                    rank_wt = result_postfusion['rank_wt']
                    # blosum_rank_mt = mutation_to_model_to_results[mutation]['blosum62']['rank_mt']

                    ax.scatter(rank_mt, y_locations[i_mut_post],
                            color=lighten(*MODEL_TO_COLOR[model]),
                            marker='<' if rank_mt < rank_wt else '>',
                            # marker='o',
                            s=rank_mt_to_marker_size(rank_mt, base_marker_size) if not use_perc_bucket or model == 'rosetta' else perc_bucket_to_marker_size(result_postfusion['perc_bucket'], base_marker_size))

                    ax.scatter(rank_wt, y_locations[i_mut_post],
                            color=lighten(*MODEL_TO_COLOR[model]),
                            marker='o',
                            facecolor='white', # empty marker
                            s=base_marker_size)

                    # ax.scatter(blosum_rank_mt, y_locations[i_mut],
                    #         color='black',
                    #         marker='x',
                    #         s=base_marker_size)

                    # ax.scatter((rank_wt + rank_mt)/2, y_locations[i_mut],
                    #         color=MODEL_TO_COLOR[model],
                    #         marker='<' if rank_mt < rank_wt else '>',
                    #         s=base_marker_size+20)
                    
                    # draw_horizontal_edge_line(ax, rank_wt, base_marker_size, rank_mt, base_marker_size, y_locations[i_mut], color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)
                    ax.plot([rank_wt, rank_mt], [y_locations[i_mut_post]]*2, color=lighten(*MODEL_TO_COLOR[model]), ls='--', linewidth=2, zorder=0)

                    # put asterisks on some of the rosetta mutations...
                    if model == 'rosetta' and (antigen == 'denv_e' or (antigen == 'hmpv_f' and i_mut < 9)):
                        y_offset = 0.1  # adjust depending on your y-axis scale
                        x_middle = (rank_wt + rank_mt) / 2
                        ax.text(x_middle, y_locations[i_mut_post] - y_offset, r"$\dagger$", 
                                ha='center', va='center', fontsize=12, color='black', zorder=5)

                    # also draw faint horizontal lines behind the points for clarity
                    ax.plot([0, 21],
                            [y_locations[i_mut_post]]*2,
                            color='lightgray',
                            linewidth=0.5,
                            zorder=-1)
            
            edge_offset = 0.5
            ax.set_ylim(min(y_locations) - edge_offset, max(y_locations) + edge_offset)
            if i_model == 0:
                yticks = [(y_locations[i] + y_locations[i+1]) / 2 for i in range(0, len(y_locations)-1, 2)]
                ax.set_yticks(yticks)
                ax.set_yticklabels(mutations_in_order, fontsize=fontsize)
            else:
                ax.set_yticks([])

            ax.set_xlim(0, 21)
            if i_antigen == num_antigens - 1:
                ax.set_xticks([1, 5, 10, 15, 20])
                # ax.set_xlabel('Mutation Rank', fontsize=fontsize)
                ax.tick_params(axis='x', labelsize=fontsize-2)
            else:
                ax.xaxis.set_tick_params(length=0)
            
            if i_antigen == 0:
                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=fontsize)

            # # eliminate the tick thingy on the y-axis ticks
            # ax.yaxis.set_tick_params(length=0)
            
            ax.invert_yaxis()
    
    plt.tight_layout()

    left = 0.28
    right = 0.98
    top = 0.93
    bottom = 0.095
    
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    fig.text(left + (right-left)/2, 0.055, 'amino-acid rank $r$', va='center', ha='center', fontsize=fontsize+2)

    for i, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        # axs[i, 0] gives the first column of the i-th row
        ax = axs[i, 0]

        pos = ax.get_position()

        # antigen name
        y_center = pos.y0 + pos.height / 2
        fig.text(0.07, y_center, ANTIGEN_TO_PRETTY_NAME[antigen], va='center', ha='center', fontsize=fontsize+2)
    
        # mutation labels
        _, _, labels_in_order, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        labels_in_order = labels_in_order[::-1]
        labels_in_order_unique = []
        for label in labels_in_order:
            if label not in labels_in_order_unique:
                labels_in_order_unique.append(label)
        mutation_label_idxs = np.concatenate([[i]*np.sum(np.array(labels_in_order) == label) for i, label in enumerate(labels_in_order_unique)])
        
        num_mutations = len(labels_in_order)

        y0 = pos.y0
        for i_label, label in enumerate(labels_in_order_unique):
            num_mutations_of_label = np.sum(np.array(mutation_label_idxs) == i_label)
            label_height = pos.height * (num_mutations_of_label / num_mutations)
            y_label = y0 + label_height / 2
            fig.text(0.19, y_label, mutation_label_to_pretty_name(label), va='center', ha='center', fontsize=fontsize)
            y0 += label_height
    
    # --- Labels ---
    labels = [
        r"$r_{\text{wt}}$",
        r"$r_{\text{mt}}$ ≤ 3",
        r"3 < $r_{\text{mt}}$ ≤ 6",
        r"$r_{\text{mt}}$ > 6"
    ]

    # --- Define paired triangle handles ---
    pair1 = (
        Line2D([], [], marker='<', markersize=13, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=13, color='black', linestyle='None')
    )
    pair2 = (
        Line2D([], [], marker='<', markersize=10, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=10, color='black', linestyle='None')
    )
    pair3 = (
        Line2D([], [], marker='<', markersize=6, color='black', linestyle='None'),
        Line2D([], [], marker='>', markersize=6, color='black', linestyle='None')
    )

    # --- Combine all handles ---
    custom_handles = [
        Line2D([], [], marker='o', markersize=7, color='black', markerfacecolor='none', linestyle='None'),  # WT rank
        pair1,  # MT rank ≤ 3
        pair2,  # 3 < MT rank ≤ 6
        pair3   # MT rank > 6
    ]
    
    fig.legend(
        custom_handles,
        labels,
        handler_map={tuple: HandlerTuple(ndivide=None)},  # This tells matplotlib to keep pairs together
        frameon=True,
        handletextpad=1,
        loc='center',
        bbox_to_anchor=(0.66, 0.02),
        fontsize=14,
        ncols=4,
    )
        
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__use_perc_bucket={use_perc_bucket}.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__use_perc_bucket={use_perc_bucket}.pdf', dpi=300)
    plt.close()




def get_aminoacids_scores(model, row):
    if 'hermes' in model:
        pattern = 'logit_{aa}'
    elif 'proteinmpnn' in model:
        pattern = 'log_p_{aa}'
    elif 'rosetta' in model:
        pattern = 'score_{aa}'
    elif 'thermompnn' in model:
        pattern = 'ddG_pred_{aa}'
    else:
        raise ValueError()

    aa_scores = [row[pattern.format(aa=aa)] for aa in AMINOACIDS]

    return aa_scores


def get_scores_antigen_model(mutations_in_order, mutation_to_model_to_results, model, normalize_by_average_proba=False):

    if normalize_by_average_proba and model != 'rosetta':
        avg_log_probas_matrix_df = pd.read_csv(f"/gscratch/stf/gvisan01/hermes_inference/experiments/average_prediction_matrices/T2837_all_sites/mean_all/all/matrices/{model}.csv", index_col=0)

    data = np.zeros((len(mutations_in_order), len(AMINOACIDS)))

    for i_mut, mutation in enumerate(mutations_in_order):
        result = mutation_to_model_to_results[mutation][model]
        
        aa_scores = np.array(get_aminoacids_scores(model, result))

        # subtract wt score
        wt_aa = mutation[0]
        wt_score = aa_scores[AMINOACIDS.index(wt_aa)]
        aa_scores = aa_scores - wt_score

        if normalize_by_average_proba and model != 'rosetta':
            base_wt_score = avg_log_probas_matrix_df.loc[wt_aa, wt_aa]
            base_aa_scores = avg_log_probas_matrix_df.loc[wt_aa].values - base_wt_score
            aa_scores -= base_aa_scores

        data[i_mut, :] = aa_scores
    
    return data



def filter_only_positive(df, antigen):
    df_base = pd.read_csv(f'./{antigen}/mutations.csv')
    df_base = df_base.loc[:, ['mutation', 'type']]
    if "type" in df.columns:
        df = df.drop(columns=["type"], inplace=False)
    df = df.merge(df_base, on=['mutation'])
    return df.loc[df["type"] == "positive"]


def pre_post_scatterplot_norm(antigen_to_mutation_to_model_to_results):

    fig, axs = plt.subplots(ncols=len(MODELS), figsize=(len(MODELS)*3, 4), sharex=True, sharey=True)

    for i, model in enumerate(MODELS):

        pre_wt_rank = []
        pre_mt_rank = []
        post_wt_rank = []
        post_mt_rank = []

        for antigen in antigen_to_mutation_to_model_to_results:

            mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results, mutation_to_model_to_results_postfusion = antigen_to_mutation_to_model_to_results[antigen]

            for mutation in mutations_in_order:

                result_pre = mutation_to_model_to_results[mutation][model]
                result_post = mutation_to_model_to_results_postfusion[mutation][model]

                if result_post is not None:
                    pre_wt_rank.append(result_pre['rank_wt'])
                    pre_mt_rank.append(result_pre['rank_mt'])
                    post_wt_rank.append(result_post['rank_wt'])
                    post_mt_rank.append(result_post['rank_mt'])
        
        pre_norm_rank = (np.array(pre_mt_rank) - np.array(pre_wt_rank)) / np.array(pre_wt_rank)
        post_norm_rank = (np.array(post_mt_rank) - np.array(post_wt_rank)) / np.array(post_wt_rank)

        axs[i].scatter(pre_norm_rank, post_norm_rank, color=MODEL_TO_COLOR[model], alpha=0.5)
        # plot diagonal line y=x for reference
        axs[i].plot([0, 1], [0, 1], color='black', ls='--', transform=axs[i].transAxes)
        axs[i].axvline(x=0, color='black', ls='--')
        axs[i].axhline(y=0, color='black', ls='--')
        axs[i].grid(ls=':', alpha=0.5)
        axs[i].set_title(MODEL_TO_PRETTY_NAME[model])
        axs[i].set_xlabel('pre-fusion normalized rank')
        if i == 0: axs[i].set_ylabel('post-fusion normalized rank')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/pre_vs_post__normalized_rank__scatterplot.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/pre_vs_post__normalized_rank__scatterplot.pdf', dpi=300)
    plt.close()



def pre_post_scatterplot_diff(antigen_to_mutation_to_model_to_results, proline_only=False):

    if proline_only:
        proline_only_str = "__proline_only"
    else:
        proline_only_str = ""

    fontsize = 14

    fig, axs = plt.subplots(ncols=len(MODELS), figsize=(len(MODELS)*2.9, 3.5), sharex=True, sharey=True)

    for i, model in enumerate(MODELS):

        pre_wt_rank = []
        pre_mt_rank = []
        post_wt_rank = []
        post_mt_rank = []

        for antigen in antigen_to_mutation_to_model_to_results:

            mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results, mutation_to_model_to_results_postfusion = antigen_to_mutation_to_model_to_results[antigen]

            for mutation in mutations_in_order:

                if proline_only and not mutation.endswith("P"):
                    continue

                result_pre = mutation_to_model_to_results[mutation][model]
                result_post = mutation_to_model_to_results_postfusion[mutation][model]

                if result_post is not None:
                    pre_wt_rank.append(result_pre['rank_wt'])
                    pre_mt_rank.append(result_pre['rank_mt'])
                    post_wt_rank.append(result_post['rank_wt'])
                    post_mt_rank.append(result_post['rank_mt'])
        
        pre_mt_rank_arr = np.array(pre_mt_rank)
        pre_norm_rank = (pre_mt_rank_arr - np.array(pre_wt_rank))
        post_norm_rank = (np.array(post_mt_rank) - np.array(post_wt_rank))

        mask_s = pre_mt_rank_arr > 6
        mask_m = (pre_mt_rank_arr > 3) & (pre_mt_rank_arr <= 6)
        mask_l = pre_mt_rank_arr <= 3

        s_s, s_m, s_l = 20, 60, 150

        axs[i].scatter(pre_norm_rank[mask_s], post_norm_rank[mask_s], color=MODEL_TO_COLOR[model], alpha=0.5, s=s_s)
        axs[i].scatter(pre_norm_rank[mask_m], post_norm_rank[mask_m], color=MODEL_TO_COLOR[model], alpha=0.5, s=s_m)
        axs[i].scatter(pre_norm_rank[mask_l], post_norm_rank[mask_l], color=MODEL_TO_COLOR[model], alpha=0.5, s=s_l)
        axs[1].set_xlim(-20, 20)
        axs[1].set_ylim(-20, 20)
        axs[i].axvline(x=0, color='black', ls='--', alpha=0.5)
        axs[i].axhline(y=0, color='black', ls='--', alpha=0.5)
        axs[i].grid(ls=':', alpha=0.5)
        axs[i].set_title(MODEL_TO_PRETTY_NAME_LESS_LINES[model], fontsize=fontsize)
        axs[i].set_xlabel(r'pre-fusion $r_{mt} - r_{wt}$', fontsize=fontsize)
        if i == 0: axs[i].set_ylabel(r'post-fusion $r_{mt} - r_{wt}$', fontsize=fontsize)
        axs[i].tick_params(axis='both', which='major', labelsize=fontsize-2)

        # plot the number of points in each quadrant
        num_quadrant_1 = np.sum((pre_norm_rank > 0) & (post_norm_rank > 0))
        num_quadrant_2 = np.sum((pre_norm_rank < 0) & (post_norm_rank > 0))
        num_quadrant_3 = np.sum((pre_norm_rank < 0) & (post_norm_rank < 0))
        num_quadrant_4 = np.sum((pre_norm_rank > 0) & (post_norm_rank < 0))
        axs[i].text(0.05, 0.95, f'{num_quadrant_2}', transform=axs[i].transAxes, ha='left', va='top', fontsize=fontsize, color='black')
        axs[i].text(0.95, 0.95, f'{num_quadrant_1}', transform=axs[i].transAxes, ha='right', va='top', fontsize=fontsize, color='black')
        axs[i].text(0.05, 0.05, f'{num_quadrant_3}', transform=axs[i].transAxes, ha='left', va='bottom', fontsize=fontsize, color='black')
        axs[i].text(0.95, 0.05, f'{num_quadrant_4}', transform=axs[i].transAxes, ha='right', va='bottom', fontsize=fontsize, color='black')

    legend_handles = [
        axs[-1].scatter([], [], s=s_l, color='gray', alpha=0.5, label=r'pre-fus. $r_{mt} \leq 3$'),
        axs[-1].scatter([], [], s=s_m, color='gray', alpha=0.5, label=r'pre-fus. $3 < r_{mt} \leq 6$'),
        axs[-1].scatter([], [], s=s_s, color='gray', alpha=0.5, label=r'pre-fus. $r_{mt} > 6$'),
    ]
    axs[-1].legend(handles=legend_handles, fontsize=fontsize-5, loc='lower right')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/pre_vs_post__mt_rank_minus_wt_rank{proline_only_str}__scatterplot.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/pre_vs_post__mt_rank_minus_wt_rank{proline_only_str}__scatterplot.pdf', dpi=300)
    plt.close()


def rosetta_vs_hermes_amortized_scatterplot(antigen_to_mutation_to_model_to_results):
    """Compare Rosetta vs HERMES-amortized rank differences (r_mt - r_wt) for pre- and post-fusion."""

    fontsize = 14

    rosetta = 'rosetta'
    hermes_amortized = 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'

    antigen_colors = plt.get_cmap('Dark2').colors[:5]

    fig, axs = plt.subplots(ncols=2, figsize=(6.6, 3.2), sharex=True, sharey=True)

    lim = 20

    for ax, fusion_key, title in zip(axs, ['pre', 'post'], ['Pre-fusion', 'Post-fusion']):

        all_ros = []
        all_hermes = []

        for antigen, color in zip(ANTIGENS, antigen_colors):

            mutations_in_order, _, _, mutation_to_model_to_results, mutation_to_model_to_results_postfusion = antigen_to_mutation_to_model_to_results[antigen]

            ros_diff = []
            hermes_diff = []

            for mutation in mutations_in_order:
                results = mutation_to_model_to_results if fusion_key == 'pre' else mutation_to_model_to_results_postfusion
                r_ros = results[mutation][rosetta]
                r_her = results[mutation][hermes_amortized]
                if r_ros is not None and r_her is not None:
                    ros_diff.append(r_ros['rank_mt'] - r_ros['rank_wt'])
                    hermes_diff.append(r_her['rank_mt'] - r_her['rank_wt'])

            if ros_diff:
                label = ANTIGEN_TO_PRETTY_NAME[antigen].split('\n')[0] if fusion_key == 'pre' else None
                ax.scatter(ros_diff, hermes_diff, color=color, alpha=0.6, s=40, label=label)
                all_ros.extend(ros_diff)
                all_hermes.extend(hermes_diff)

        ax.axvline(x=0, color='black', ls=':', alpha=0.4)
        ax.axhline(y=0, color='black', ls=':', alpha=0.4)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.grid(ls=':', alpha=0.3)
        ax.set_title(title, fontsize=fontsize)
        ax.set_xlabel(r'Rosetta $r_{mt} - r_{wt}$', fontsize=fontsize)
        ax.tick_params(axis='both', which='major', labelsize=fontsize-2)

        # quadrant counts, nudged away from the axes
        ros_arr = np.array(all_ros)
        hermes_arr = np.array(all_hermes)
        q1 = np.sum((ros_arr > 0) & (hermes_arr > 0))
        q2 = np.sum((ros_arr < 0) & (hermes_arr > 0))
        q3 = np.sum((ros_arr < 0) & (hermes_arr < 0))
        q4 = np.sum((ros_arr > 0) & (hermes_arr < 0))
        ax.text(0.03, 0.97, f'{q2}', transform=ax.transAxes, ha='left', va='top', fontsize=fontsize)
        ax.text(0.97, 0.97, f'{q1}', transform=ax.transAxes, ha='right', va='top', fontsize=fontsize)
        ax.text(0.03, 0.03, f'{q3}', transform=ax.transAxes, ha='left', va='bottom', fontsize=fontsize)
        ax.text(0.97, 0.03, f'{q4}', transform=ax.transAxes, ha='right', va='bottom', fontsize=fontsize)

        # line of best fit
        slope, intercept, _, _, _ = stats.linregress(ros_arr, hermes_arr)
        x_fit = np.array([-lim, lim])
        ax.plot(x_fit, slope * x_fit + intercept, color='black', lw=1.0, ls='-', zorder=5)

        pearson_r, _ = stats.pearsonr(ros_arr, hermes_arr)
        ax.text(0.70, 0.05, f'$r={pearson_r:.2f}$',
                transform=ax.transAxes, ha='center', va='bottom', fontsize=fontsize-2)

    axs[0].set_ylabel(r'HERMES-$\mathit{amortized}$ 0.50'+'\n'+r'$r_{mt} - r_{wt}$', fontsize=fontsize)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=fontsize-4, loc='center left',
               bbox_to_anchor=(0.9, 0.55), framealpha=0.7)

    plt.tight_layout(rect=[0, 0, 0.91, 1])
    plt.savefig(f'{PLOTS_DIR}/rosetta_vs_hermes_amortized__rank_diff__scatterplot.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{PLOTS_DIR}/rosetta_vs_hermes_amortized__rank_diff__scatterplot.pdf', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':

    ## ranks figures

    antigen_to_mutation_to_model_to_results = {}

    for antigen in ANTIGENS:

        results_dir = f'{antigen}/results'

        # define a consistent order for the mutations --> first by mutant group, then by position
        mutations_df = pd.read_csv(f'{antigen}/mutations.csv')
        mutations_df = mutations_df.loc[mutations_df["type"] == "positive"]
        mutations_df['position'] = mutations_df['mutation'].apply(lambda x: int(x[1:-1]))
        mutations_df = mutations_df.sort_values(by=['label', 'position'])
        mutations_in_order = mutations_df['mutation'].tolist()
        
        labels = mutations_df['label'].unique().tolist()
        mutation_label_idxs = [labels.index(mutations_df[mutations_df['mutation'] == mut]['label'].values[0]) for mut in mutations_in_order]
        labels_in_order = list(map(lambda x: 'SC12' if x == 'SC.10' else x, mutations_df['label'].tolist()))

        mutation_to_model_to_results = {mutation: {} for mutation in mutations_in_order}
        mutation_to_model_to_results_postfusion = {mutation: {} for mutation in mutations_in_order}

        for model in MODELS:

            # prefusion
            results_df = filter_only_positive(pd.read_csv(f'{results_dir}/{model}.csv'), antigen)
            for mutation in mutations_in_order:
                row = results_df[results_df['mutation'] == mutation].iloc[0]
                mutation_to_model_to_results[mutation][model] = row
            
            # postfusion
            try:
                results_df = filter_only_positive(pd.read_csv(f'{results_dir}/{model}_postfusion.csv'), antigen)
                for mutation in mutations_in_order:
                    if mutation in results_df['mutation'].values:
                        row = results_df[results_df['mutation'] == mutation].iloc[0]
                        mutation_to_model_to_results_postfusion[mutation][model] = row
                    else:
                        mutation_to_model_to_results_postfusion[mutation][model] = None
            except:
                for mutation in mutations_in_order:
                    mutation_to_model_to_results_postfusion[mutation][model] = None
                    
        antigen_to_mutation_to_model_to_results[antigen] = (mutations_in_order, mutation_label_idxs, labels_in_order, mutation_to_model_to_results, mutation_to_model_to_results_postfusion)


    make_ranks_figure_with_models_separate_postfusion(antigen_to_mutation_to_model_to_results, use_perc_bucket=False)


    # pre_post_scatterplot_norm(antigen_to_mutation_to_model_to_results)
    # pre_post_scatterplot_diff(antigen_to_mutation_to_model_to_results)
    # pre_post_scatterplot_diff(antigen_to_mutation_to_model_to_results, proline_only=True)
    # rosetta_vs_hermes_amortized_scatterplot(antigen_to_mutation_to_model_to_results)


