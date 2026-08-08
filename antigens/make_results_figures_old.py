
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

# make matplotlib compatible with illustrator
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

PLOTS_DIR = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

ANTIGENS = ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']

MODELS = ['rosetta', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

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

ANTIGEN_TO_PRETTY_NAME = {
    'rsv_f': 'RSV-F\n4JHW',
    'ha': 'HA\n7VDF',
    'hmpv_f': 'hMPV-F\n5WB0',
    'denv_e': 'DENV-E\n1OAN',
    'sars_cov_2': 'SARS-Cov-2\n6VSB',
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
        mutations_in_order, mutation_label_idxs, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order) + (len(set(mutation_label_idxs)) - 1) * mutation_label_scale)
    

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*2.5, sum(num_mutations_per_antigen)*0.32), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):

        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]

        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            y_locations = np.arange(len(mutations_in_order)) + np.array(mutation_label_idxs) * mutation_label_scale

            for i_mut, mutation in enumerate(mutations_in_order):
                result = mutation_to_model_to_results[mutation][model]
                rank_mt = result['rank_mt']
                rank_wt = result['rank_wt']
                blosum_rank_mt = mutation_to_model_to_results[mutation]['blosum62']['rank_mt']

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

    left = 0.33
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


def get_log_ratio_with_average_probas(mutations_in_order, mutation_to_model_to_results, model):

    avg_log_probas_matrix_df = pd.read_csv(f"/gscratch/stf/gvisan01/hermes_inference/experiments/average_prediction_matrices/T2837_all_sites/mean_all/all/matrices/{model}.csv", index_col=0)

    data = np.zeros((len(mutations_in_order), len(AMINOACIDS)))

    for i_mut, mutation in enumerate(mutations_in_order):
        result = mutation_to_model_to_results[mutation][model]

        ## NOTE: NOT normalized by the wt value here
        
        aa_scores = np.array(get_aminoacids_scores(model, result))

        wt_aa = mutation[0]
        base_aa_scores = avg_log_probas_matrix_df.loc[wt_aa].values

        data[i_mut, :] = aa_scores - base_aa_scores
    
    return data


def value_based_percentile(values):
    vals = np.array(values, dtype=float)
    lo = vals.min()
    hi = vals.max()
    return (vals - lo) / (hi - lo) * 100


def perc_mt_to_marker_size(perc_mt, base_marker_size):
    if perc_mt <= 15:
        return 185
    elif perc_mt <= 30:
        return 90
    else:
        return base_marker_size


def make_value_based_percentiles_figure_with_models_separate(antigen_to_mutation_to_model_to_results):

    fontsize = 15

    mutation_label_scale = 0.5

    base_marker_size = 35
    
    num_antigens = len(antigen_to_mutation_to_model_to_results)

    num_mutations_per_antigen = []
    for antigen in antigen_to_mutation_to_model_to_results:
        mutations_in_order, mutation_label_idxs, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order) + (len(set(mutation_label_idxs)) - 1) * mutation_label_scale)
    
    NUM_QUANTILES = 20

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*2.5, sum(num_mutations_per_antigen)*0.32), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):

        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]

        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            y_locations = np.arange(len(mutations_in_order)) + np.array(mutation_label_idxs) * mutation_label_scale

            all_scores = get_scores_antigen_model(mutations_in_order, mutation_to_model_to_results, model)

            for i_mut, mutation in enumerate(mutations_in_order):
                wt = mutation[0]
                mt = mutation[-1]
                wt_i = AMINOACIDS.index(wt)
                mt_i = AMINOACIDS.index(mt)

                percentiles = 100 - value_based_percentile(all_scores[i_mut])

                perc_wt = percentiles[wt_i]
                perc_mt = percentiles[mt_i]

                ax.scatter(perc_mt, y_locations[i_mut],
                        color=MODEL_TO_COLOR[model],
                        marker='<' if perc_mt < perc_wt else '>',
                        # marker='o',
                        s=perc_mt_to_marker_size(perc_mt, base_marker_size))

                ax.scatter(perc_wt, y_locations[i_mut],
                        color=MODEL_TO_COLOR[model],
                        marker='o',
                        facecolor='white', # empty marker
                        s=base_marker_size)

                # ax.scatter((rank_wt + rank_mt)/2, y_locations[i_mut],
                #         color=MODEL_TO_COLOR[model],
                #         marker='<' if rank_mt < rank_wt else '>',
                #         s=base_marker_size+20)
                
                # draw_horizontal_edge_line(ax, rank_wt, base_marker_size, rank_mt, base_marker_size, y_locations[i_mut], color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)
                ax.plot([perc_wt, perc_mt], [y_locations[i_mut]]*2, color=MODEL_TO_COLOR[model], linewidth=2, zorder=0)

                # put asterisks on some of the rosetta mutations...
                if model == 'rosetta' and (antigen == 'denv_e' or (antigen == 'hmpv_f' and i_mut < 9)):
                    y_offset = 0.1  # adjust depending on your y-axis scale
                    x_middle = (perc_wt + perc_mt) / 2
                    ax.text(x_middle, y_locations[i_mut] - y_offset, r"$\dagger$", 
                            ha='center', va='center', fontsize=12, color='black', zorder=5)

                # also draw faint horizontal lines behind the points for clarity
                ax.plot([-5, 105],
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

            ax.set_xlim(-5, 105)
            if i_antigen == num_antigens - 1:
                # ax.set_xticks([1, 5, 10, 15, 20])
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

    left = 0.33
    right = 0.98
    top = 0.93
    bottom = 0.095
    
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    fig.text(left + (right-left)/2, 0.055, r'$100 -$ amino-acid percentile ($\overline{perc}$)', va='center', ha='center', fontsize=fontsize+2)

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
        r"$\overline{perc}_{\text{wt}}$",
        r"$\overline{perc}_{\text{mt}}$ ≤ 15",
        r"15 < $\overline{perc}_{\text{mt}}$ ≤ 30",
        r"$\overline{perc}_{\text{mt}}$ > 30"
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
        Line2D([], [], marker='o', markersize=7, color='black', markerfacecolor='none', linestyle='None'),  # WT perc
        pair1,  # MT perc ≤ 15
        pair2,  # 15 < MT perc ≤ 30
        pair3   # MT perc > 30
    ]
    
    fig.legend(
        custom_handles,
        labels,
        handler_map={tuple: HandlerTuple(ndivide=None)},  # This tells matplotlib to keep pairs together
        frameon=True,
        handletextpad=1,
        loc='center',
        bbox_to_anchor=(0.58, 0.02),
        fontsize=14,
        ncols=4,
    )
        
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__percentiles.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/results_figure_models_separate__percentiles.pdf', dpi=300)
    plt.close()

    

def make_heatmap(antigen_to_mutation_to_model_to_results, normalize_by_average_proba=False):

    from matplotlib.patches import Rectangle

    fontsize = 15
    
    num_antigens = len(antigen_to_mutation_to_model_to_results)

    num_mutations_per_antigen = []
    for antigen in antigen_to_mutation_to_model_to_results:
        mutations_in_order, mutation_label_idxs, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order))

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*3, sum(num_mutations_per_antigen)*0.31), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    # first gather all data, necessary for making the heatmaps with consistent colorbars
    all_data = {}
    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]
        all_data[antigen] = {}
        for i_model, model in enumerate(MODELS):
            data = get_scores_antigen_model(mutations_in_order, mutation_to_model_to_results, model, normalize_by_average_proba=normalize_by_average_proba)
            all_data[antigen][model] = data

    model_to_cmap = {}
    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]
        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            curr_data = all_data[antigen][model]

            ## get all data for the colorbar
            all_data_array_model = []
            for antig in antigen_to_mutation_to_model_to_results:
                all_data_array_model.append(all_data[antig][model])
            all_data_array_model = np.vstack(all_data_array_model)

            orig_cmap = matplotlib.colormaps['RdBu']
            midpoint_shift = 1 - np.max(all_data_array_model) / (np.max(all_data_array_model) + np.abs(np.min(all_data_array_model)))
            vmin = np.min(all_data_array_model)
            vmax = np.max(all_data_array_model)
            cmap = shifted_color_map(orig_cmap, midpoint=midpoint_shift)
            model_to_cmap[model] = (cmap, vmin, vmax)
            
            ax.imshow(curr_data, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)

            ## add an 'x' on the wildtype and a border around the mutant
            for i_mut, mutation in enumerate(mutations_in_order):
                wt_aa = mutation[0]
                mt_aa = mutation[-1]
                
                wt_idx = AMINOACIDS.index(wt_aa)
                mt_idx = AMINOACIDS.index(mt_aa)

                ax.text(wt_idx, i_mut,
                        'x',
                        color='black',
                        ha='center',
                        va='center',
                        fontsize=9
                )

                rect = Rectangle(
                    (mt_idx - 0.5, i_mut - 0.5),  # bottom-left corner
                    1, 1,                     # width and height
                    edgecolor='black',
                    facecolor='none',
                    linewidth=1
                )
                ax.add_patch(rect)

            if i_model == 0:
                ax.set_yticks(np.arange(len(mutations_in_order)))
                ax.set_yticklabels(mutations_in_order, fontsize=fontsize)
            else:
                ax.set_yticks([])

            if i_antigen == num_antigens - 1:
                ax.set_xticks(np.arange(len(AMINOACIDS)), list(AMINOACIDS))
                # ax.set_xlabel('Mutation Rank', fontsize=fontsize)
                ax.tick_params(axis='x', labelsize=fontsize-3)
                for aa_i, aa in enumerate(AMINOACIDS):
                    plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
            else:
                ax.xaxis.set_tick_params(length=0)
            
            if i_antigen == 0:
                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=fontsize)

            # # eliminate the tick thingy on the y-axis ticks
            # ax.yaxis.set_tick_params(length=0)
            
            # ax.invert_yaxis()
    
    plt.tight_layout()

    left = 0.18
    right = 0.99
    top = 0.92
    bottom = 0.13
    
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    for i, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        # axs[i, 0] gives the first column of the i-th row
        ax = axs[i, 0]

        pos = ax.get_position()

        # antigen name
        y_center = pos.y0 + pos.height / 2
        fig.text(0.055, y_center, ANTIGEN_TO_PRETTY_NAME[antigen], va='center', ha='center', fontsize=fontsize)
    
    ## place the colormaps below each subplot!!!
    import matplotlib as mpl
    for i_model, model in enumerate(MODELS):
        ax = axs[-1, i_model]
        
        pos = ax.get_position()

        cmap, vmin, vmax = model_to_cmap[model]

        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax))

        cbar_ax = fig.add_axes([pos.x0, 0.06, pos.width, 0.03])  # vertical on right
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    
    from matplotlib.patches import Patch
    ## place the legend of aminoacids now
    legend_elements = [Patch(facecolor=color, edgecolor=color, label=label) for label, color in AA_TYPE_TO_COLOR.items()]

    fig.legend(handles=legend_elements, loc='center', frameon=False, bbox_to_anchor=(0.59, 0.02), ncol=5, fontsize=fontsize-3)

    if normalize_by_average_proba:
        normalize_by_average_proba__str = '__normalized_by_average_proba'
    else:
        normalize_by_average_proba__str = ''

    plt.savefig(f'{PLOTS_DIR}/heatmap{normalize_by_average_proba__str}.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/heatmap{normalize_by_average_proba__str}.pdf', dpi=300)
    plt.close()




def make_heatmap_of_letters(antigen_to_mutation_to_model_to_results, order_by_log_ratio=False):

    from matplotlib.patches import Rectangle

    fontsize = 15
    
    num_antigens = len(antigen_to_mutation_to_model_to_results)

    num_mutations_per_antigen = []
    for antigen in antigen_to_mutation_to_model_to_results:
        mutations_in_order, mutation_label_idxs, _, _ = antigen_to_mutation_to_model_to_results[antigen]
        num_mutations_per_antigen.append(len(mutations_in_order))

    ncols = len(MODELS)
    nrows = num_antigens
    fig, axs = plt.subplots(figsize=(ncols*3, sum(num_mutations_per_antigen)*0.3), ncols=len(MODELS), nrows=nrows , gridspec_kw={'height_ratios': num_mutations_per_antigen}, sharex=True)

    # first gather all data, necessary for making the heatmaps with consistent colorbars
    all_data = {}
    all_log_ratios = {}
    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]
        all_data[antigen] = {}
        all_log_ratios[antigen] = {}
        for i_model, model in enumerate(MODELS):
            data = get_scores_antigen_model(mutations_in_order, mutation_to_model_to_results, model)
            all_data[antigen][model] = data
            if model != 'rosetta':
                log_ratio = get_log_ratio_with_average_probas(mutations_in_order, mutation_to_model_to_results, model)
                all_log_ratios[antigen][model] = log_ratio

    for i_antigen, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        mutations_in_order, mutation_label_idxs, _, mutation_to_model_to_results = antigen_to_mutation_to_model_to_results[antigen]
        for i_model, model in enumerate(MODELS):
            ax = axs[i_antigen, i_model]

            curr_data = all_data[antigen][model]

            if model == 'rosetta':
                ax.imshow(np.full((len(mutations_in_order), 20), np.nan), cmap='Reds', aspect='auto')
            else:
                sorted_log_ratios = []
            # else:
            #     ax.imshow(all_log_ratios[antigen][model], cmap='cividis', aspect='auto')
            
            for i_mut, mutation in enumerate(mutations_in_order):

                if order_by_log_ratio and model != 'rosetta':
                    data_row = all_log_ratios[antigen][model][i_mut, :]
                else:
                    data_row = curr_data[i_mut, :]

                sorted_idxs = np.argsort(data_row)[::-1]
                for i_aa, sort_idx in enumerate(sorted_idxs):
                    ax.text(i_aa+0.0, i_mut, AMINOACIDS[sort_idx], ha='center', va='center', color=AA_TO_COLOR[AMINOACIDS[sort_idx]], fontsize=12, zorder=10)
                
                mt_idx = list(np.array(list(AMINOACIDS))[sorted_idxs]).index(mutation[-1])
                rect = Rectangle(
                    (mt_idx - 0.5, i_mut - 0.5),  # bottom-left corner
                    1, 1,                     # width and height
                    edgecolor='lightgreen',
                    facecolor='none',
                    linewidth=1.5
                )
                ax.add_patch(rect)

                if model != 'rosetta':
                    sorted_log_ratios.append(all_log_ratios[antigen][model][i_mut, :][sorted_idxs])
            
            if model != 'rosetta':

                sorted_log_ratios = np.vstack(sorted_log_ratios)

                orig_cmap = matplotlib.colormaps['RdBu']
                vmin = min(np.min(sorted_log_ratios), 0)
                vmax = max(np.max(sorted_log_ratios), 0)
                midpoint_shift = 1 - vmax / (vmax + np.abs(vmin))
                cmap = shifted_color_map(orig_cmap, midpoint=midpoint_shift)

                # model_to_cmap[model] = (cmap, vmin, vmax)

                ax.imshow(sorted_log_ratios, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)


            # ax.set_xlim(0, len(AMINOACIDS))

            if i_model == 0:
                ax.set_yticks(np.arange(len(mutations_in_order)))
                ax.set_yticklabels(mutations_in_order, fontsize=fontsize)
            else:
                ax.set_yticks([])

            ax.set_xticks([])
            ax.xaxis.set_tick_params(length=0)
            
            if i_antigen == 0:
                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=fontsize)

            # # eliminate the tick thingy on the y-axis ticks
            # ax.yaxis.set_tick_params(length=0)
            
            # ax.invert_yaxis()
    
    plt.tight_layout()

    left = 0.18
    right = 0.99
    top = 0.92
    bottom = 0.05
    
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    if order_by_log_ratio:
        fig.text(left + (right-left)/2, 0.025, 'amino-acids in surprise order (left is high surprise)', va='center', ha='center', fontsize=fontsize+2)
    else:
        fig.text(left + (right-left)/2, 0.025, 'amino-acids in rank order (left is low rank)', va='center', ha='center', fontsize=fontsize+2)

    for i, antigen in enumerate(antigen_to_mutation_to_model_to_results):
        # axs[i, 0] gives the first column of the i-th row
        ax = axs[i, 0]

        pos = ax.get_position()

        # antigen name
        y_center = pos.y0 + pos.height / 2
        fig.text(0.055, y_center, ANTIGEN_TO_PRETTY_NAME[antigen], va='center', ha='center', fontsize=fontsize)


    plt.savefig(f'{PLOTS_DIR}/heatmap_of_letters__order_by_log_ratio={order_by_log_ratio}.png', dpi=300)
    plt.savefig(f'{PLOTS_DIR}/heatmap_of_letters__order_by_log_ratio={order_by_log_ratio}.pdf', dpi=300)
    plt.close()



if __name__ == '__main__':

    ## ranks figures

    antigen_to_mutation_to_model_to_results = {}

    for antigen in ANTIGENS:

        results_dir = f'{antigen}/results'

        # define a consistent order for the mutations --> first by mutant group, then by position
        mutations_df = pd.read_csv(f'{antigen}/mutations.csv')
        mutations_df['position'] = mutations_df['mutation'].apply(lambda x: int(x[1:-1]))
        mutations_df = mutations_df.sort_values(by=['label', 'position'])
        mutations_in_order = mutations_df['mutation'].tolist()
        
        labels = mutations_df['label'].unique().tolist()
        mutation_label_idxs = [labels.index(mutations_df[mutations_df['mutation'] == mut]['label'].values[0]) for mut in mutations_in_order]
        labels_in_order = list(map(lambda x: 'SC12' if x == 'SC.10' else x, mutations_df['label'].tolist()))

        mutation_to_model_to_results = {mutation: {} for mutation in mutations_in_order}

        for model in MODELS:
            results_df = pd.read_csv(f'{results_dir}/{model}.csv')

            for mutation in mutations_in_order:
                # grab mutation results
                row = results_df[results_df['mutation'] == mutation].iloc[0]
                mutation_to_model_to_results[mutation][model] = row
        
        ## blosum62 mt rank
        df_antigen_table = pd.read_csv('antigen_table.csv')
        df_antigen = df_antigen_table[df_antigen_table['antigen name'] == antigen]
        blosum62_mt_ranks = {}
        for _, row in df_antigen.iterrows():
            mutation = row['mutation']
            blosum62_mt_rank = row['B62 rank']
            blosum62_mt_ranks[mutation] = blosum62_mt_rank
            mutation_to_model_to_results[mutation]['blosum62'] = {'rank_mt': blosum62_mt_rank}
        
        antigen_to_mutation_to_model_to_results[antigen] = (mutations_in_order, mutation_label_idxs, labels_in_order, mutation_to_model_to_results)


    make_ranks_figure_with_models_separate(antigen_to_mutation_to_model_to_results, use_perc_bucket=False)

    # make_heatmap(antigen_to_mutation_to_model_to_results, False)
    # make_heatmap(antigen_to_mutation_to_model_to_results, True)

    # make_heatmap_of_letters(antigen_to_mutation_to_model_to_results, False)
    # make_heatmap_of_letters(antigen_to_mutation_to_model_to_results, True)

    # make_value_based_percentiles_figure_with_models_separate(antigen_to_mutation_to_model_to_results)


