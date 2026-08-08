


import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm

from scipy.stats import spearmanr
sys.path.append('..')
from aa_properties.constants import HYDROPHOBIC_PROPS, STERIC_PROPS, ELECTRONIC_PROPS, PROP_TYPE_TO_PROPS, PROP_TYPES, ALL_PROPS, PROP_TYPE_TO_COLOR

def create_white_to_color_cmap(color_name, cmap_name='custom_cmap'):
    """Creates a colormap from white to the specified color."""
    return mcolors.LinearSegmentedColormap.from_list(cmap_name, ['white', color_name])


# MODEL_TO_PRETTY_NAME = {
#     'thermompnn': 'ThermoMPNN\n+ Megascale',

#     'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

#     'hermes_py_050': 'HERMES-fixed 0.50',
#     'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES\n-FT_relaxed 0.50',
#     'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.50',
#     'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES-fixed 0.50\n+ cDNA117k',
#     'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES-fixed 0.50\n+ Megascale',

#     'blosum62': r'BLOSUM62',
#     'neg_ddg': r'$-\Delta\Delta G$',
# }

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

    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',

    'blosum62': r'BLOSUM62',
    'neg_ddg': r'$-\Delta\Delta G$',
}


BLOSUM62 = {
    'C': {'C': 9, 'S': -1, 'T': -1, 'A': 0, 'G': -3, 'P': -3, 'D': -3, 'E': -4, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': -2, 'Y': -2, 'F': -2},
    'S': {'C': -1, 'S': 4, 'T': 1, 'A': 1, 'G': 0, 'P': -1, 'D': 0, 'E': 0, 'Q': 0, 'N': 1, 'H': -1, 'R': -1, 'K': 0, 'M': -1, 'I': -2, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -2},
    'T': {'C': -1, 'S': 1, 'T': 5, 'A': 0, 'G': -2, 'P': -1, 'D': -1, 'E': -1, 'Q': -1, 'N': 0, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -2, 'Y': -2, 'F': -2},
    'A': {'C': 0, 'S': 1, 'T': 0, 'A': 4, 'G': 0, 'P': -1, 'D': -2, 'E': -1, 'Q': -1, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -3, 'Y': -2, 'F': -2},
    'G': {'C': -3, 'S': 0, 'T': -2, 'A': 0, 'G': 6, 'P': -2, 'D': -1, 'E': -2, 'Q': -2, 'N': 0, 'H': -2, 'R': -2, 'K': -2, 'M': -3, 'I': -4, 'L': -4, 'V': -3, 'W': -2, 'Y': -3, 'F': -3},
    'P': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': 7, 'D': -1, 'E': -1, 'Q': -1, 'N': -1, 'H': -2, 'R': -2, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -4, 'Y': -3, 'F': -4},
    'D': {'C': -3, 'S': 0, 'T': -1, 'A': -2, 'G': -1, 'P': -1, 'D': 6, 'E': 2, 'Q': 0, 'N': 1, 'H': -1, 'R': -2, 'K': -1, 'M': -3, 'I': -3, 'L': -4, 'V': -3, 'W': -4, 'Y': -3, 'F': -3},
    'E': {'C': -4, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 2, 'E': 5, 'Q': 2, 'N': 0, 'H': 0, 'R': 0, 'K': 1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'Q': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 0, 'E': 2, 'Q': 5, 'N': 0, 'H': 0, 'R': 1, 'K': 1, 'M': 0, 'I': -3, 'L': -2, 'V': -2, 'W': -2, 'Y': -1, 'F': -3},
    'N': {'C': -3, 'S': 1, 'T': 0, 'A': -2, 'G': 0, 'P': -2, 'D': 1, 'E': 0, 'Q': 0, 'N': 6, 'H': 1, 'R': 0, 'K': 0, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -4, 'Y': -2, 'F': -3},
    'H': {'C': -3, 'S': -1, 'T': -2, 'A': -2, 'G': -2, 'P': -2, 'D': -1, 'E': 0, 'Q': 0, 'N': 1, 'H': 8, 'R': 0, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -2, 'Y': 2, 'F': -1},
    'R': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': -2, 'D': -2, 'E': 0, 'Q': 1, 'N': 0, 'H': 0, 'R': 5, 'K': 2, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': -3, 'Y': -2, 'F': -3},
    'K': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': -1, 'E': 1, 'Q': 1, 'N': 0, 'H': -1, 'R': 2, 'K': 5, 'M': -1, 'I': -3, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'M': {'C': -1, 'S': -1, 'T': -1, 'A': -1, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': 0, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': 5, 'I': 1, 'L': 2, 'V': 1, 'W': -1, 'Y': -1, 'F': 0},
    'I': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': 1, 'I': 4, 'L': 2, 'V': 3, 'W': -3, 'Y': -1, 'F': 0},
    'L': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -4, 'E': -3, 'Q': -2, 'N': -3, 'H': -3, 'R': -2, 'K': -2, 'M': 2, 'I': 2, 'L': 4, 'V': 1, 'W': -2, 'Y': -1, 'F': 0},
    'V': {'C': -1, 'S': -2, 'T': 0, 'A': 0, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': -2, 'N': -3, 'H': -3, 'R': -3, 'K': -2, 'M': 1, 'I': 3, 'L': 1, 'V': 4, 'W': -3, 'Y': -1, 'F': -1},
    'W': {'C': -2, 'S': -3, 'T': -2, 'A': -3, 'G': -2, 'P': -4, 'D': -4, 'E': -3, 'Q': -2, 'N': -4, 'H': -2, 'R': -3, 'K': -3, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': 11, 'Y': 2, 'F': 1},
    'Y': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -3, 'D': -3, 'E': -2, 'Q': -1, 'N': -2, 'H': 2, 'R': -2, 'K': -2, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': 2, 'Y': 7, 'F': 3},
    'F': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -4, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -1, 'R': -3, 'K': -3, 'M': 0, 'I': 0, 'L': 0, 'V': -1, 'W': 1, 'Y': 3, 'F': 6}
}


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

MODEL_TO_CMAP = {
    'stability_oracle': create_white_to_color_cmap(brown),
    'thermompnn': create_white_to_color_cmap(brown),

    'proteinmpnn_v_48_002': create_white_to_color_cmap(gray),
    'proteinmpnn_v_48_030': create_white_to_color_cmap(gray),

    'hermes_py_000': create_white_to_color_cmap(blue),
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': create_white_to_color_cmap(red),
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(pink),
    'hermes_py_000_ft_cdna117k_ddg_st': create_white_to_color_cmap(purple),
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(olive),
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': create_white_to_color_cmap(green),
    'hermes_py_050_ft_mega_thermompnn_ddg_st': create_white_to_color_cmap(gray),

    'hermes_py_050': create_white_to_color_cmap(blue),
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': create_white_to_color_cmap(red),
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(pink),
    'hermes_py_050_ft_cdna117k_ddg_st': create_white_to_color_cmap(purple),
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(olive),
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': create_white_to_color_cmap(green),
    'hermes_py_050_ft_mega_thermompnn_ddg_st': create_white_to_color_cmap(gray),

    'blosum62': create_white_to_color_cmap(gray),
    'neg_ddg': create_white_to_color_cmap(orange),
    'neg_ddg_binary': create_white_to_color_cmap(orange),

    'hermes_bp_000': create_white_to_color_cmap(blue),
    'hermes_bp_000_ft_casp12_perc0p5_relaxed_pred': create_white_to_color_cmap(red),
    'hermes_bp_000__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(pink),
    'hermes_bp_000_ft_cdna117k_ddg_st': create_white_to_color_cmap(purple),
    'hermes_bp_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(olive),
    'hermes_bp_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': create_white_to_color_cmap(green),

    'hermes_bp_050': create_white_to_color_cmap(blue),
    'hermes_bp_050_ft_casp12_perc0p5_relaxed_pred': create_white_to_color_cmap(red),
    'hermes_bp_050__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(pink),
    'hermes_bp_050_ft_cdna117k_ddg_st': create_white_to_color_cmap(purple),
    'hermes_bp_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': create_white_to_color_cmap(olive),
    'hermes_bp_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': create_white_to_color_cmap(green),
}

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

special_cases = gray
hydrophobic = orange
polar = purple
positive = red
negative = blue

AA_TYPE_TO_COLOR = {
    'special cases': special_cases,
    'hydrophobic': hydrophobic,
    'polar uncharged': polar,
    'positively charged': positive,
    'negatively charged': negative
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

def get_model_df(model, matrix_type=None, loc=None):
    '''
    location can be: [all, surface, core, interface]
    '''

    if model == 'blosum62':
        matrix_df = pd.DataFrame(BLOSUM62, dtype=float)
        set_diagonal_to_zero = False
    elif model == 'neg_ddg':
        matrix_df = pd.read_csv(f'./{matrix_type}/{loc}/matrices/{model}.csv', index_col=0)
        set_diagonal_to_zero = True # since from the data it's nan as there aren't any examples
    else:
        matrix_df = pd.read_csv(f'./{matrix_type}/{loc}/matrices/{model}.csv', index_col=0)
        set_diagonal_to_zero = True

    return reorder_matrix(matrix_df, set_diagonal_to_zero=set_diagonal_to_zero)


def reorder_matrix(df_matrix, aminoacids: str = AMINOACIDS, set_diagonal_to_zero: bool = False): # diagonal should be zero for all models except for BLOSUM62, sometimes previous processing made it be nan
    df_matrix =  df_matrix.loc[list(aminoacids), list(aminoacids)]

    if set_diagonal_to_zero:
        for i in range(20):
            df_matrix.iloc[i, i] = 0.0
    
    return df_matrix


def robust_spearmanr(df_matrix1, df_matrix2, return_points=False, exclude_diagonal=True):

    matrix1 = df_matrix1.values.copy()
    matrix2 = df_matrix2.values.copy()

    if exclude_diagonal:
        for i in range(20):
            matrix1[i, i] = np.nan
            matrix2[i, i] = np.nan

    matrix1_flat = matrix1.flatten()
    matrix2_flat = matrix2.flatten()

    # they differ sometimes because two properties have a NaN
    mask1 = ~np.isnan(matrix1_flat)
    mask2 = ~np.isnan(matrix2_flat)
    mask = np.logical_and(mask1, mask2)

    matrix1_flat = matrix1_flat[mask]
    matrix2_flat = matrix2_flat[mask]

    return_value = spearmanr(matrix1_flat, matrix2_flat)
    
    if return_points:
        return_value = (return_value, (matrix1_flat, matrix2_flat))

    return return_value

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

def get_cmap(cmap):
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    return cmap

def mark_nan_entries(ax, matrix, color='black', fontsize=8):
    """Draw a small 'x' on off-diagonal NaN cells of a heatmap so they are visually distinct from zero-valued cells (both render white). The diagonal is skipped since those values should be zero anyway."""
    nan_rows, nan_cols = np.where(np.isnan(np.asarray(matrix, dtype=float)))
    for i, j in zip(nan_rows, nan_cols):
        if i == j:
            continue
        ax.text(j, i, 'x', ha='center', va='center', color=color, fontsize=fontsize)

def spearman_heatmap(df_heatmap, models_to_consider, outpath, title, fontsize, figsize):

    import seaborn as sns

    # only keep columns and index in models_to_consider
    df_heatmap = df_heatmap.loc[models_to_consider, models_to_consider]

    ticklabels = [MODEL_TO_PRETTY_NAME[model] for model in df_heatmap.columns]

    # exclude the upper triangle
    for i in range(df_heatmap.shape[0]):
        for j in range(i+1, df_heatmap.shape[1]):
            df_heatmap.iloc[i, j] = np.nan

    # make heatmap of this matrix, set the cmap range between 0 and 1, put title on colorbar, set fontsize of numbers in heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(df_heatmap, cmap='plasma', vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": fontsize})
    plt.xticks(np.arange(len(ticklabels))+0.5, ticklabels, rotation=70, fontsize=fontsize, ha='right')
    plt.yticks(np.arange(len(ticklabels))+0.5, ticklabels, rotation=0, fontsize=fontsize)
    plt.title(title, fontsize=fontsize+2)

    # set fontsize of tickpabels in the colorbar
    cbar = plt.gcf().axes[-1]
    cbar.tick_params(labelsize=fontsize)

    plt.tight_layout()
    plt.savefig(outpath[:-4] + '.pdf')
    plt.savefig(outpath[:-4] + '.png')
    plt.close()



def get_m_model_label(matrix_type):
    if matrix_type.startswith('mean_pred_stab'):
        if matrix_type.endswith('symmetric'):
            return r'$M^{\mathrm{model}}_\mathbf{>\,0}$' # model sym
        else:
            return r'$M^{\mathrm{model}}_\mathbf{>\,0}$'
    elif matrix_type.startswith('mean_pred_destab'):
        if matrix_type.endswith('symmetric'):
            return r'$M^{\mathrm{model}}_\mathbf{<\,0}$' # model sym
        else:
            return r'$M^{\mathrm{model}}_\mathbf{<\,0}$'
    else:
        raise ValueError()



if __name__ == '__main__':

    # create directory for the general plots
    os.makedirs(f'./plots/', exist_ok=True)

    prop_to_df = {}
    for prop in ALL_PROPS:
        prop_to_df[prop] = reorder_matrix(pd.read_csv(f'../aa_properties/matrices/{prop}.csv', index_col=0))

    handles = [(Patch(color=PROP_TYPE_TO_COLOR[prop_type], alpha=0.6, label=prop_type)) for prop_type in PROP_TYPES]
    plt.figure(figsize=(5, 5))
    plt.legend(handles=handles, loc='center', fontsize=14)
    plt.axis('off')
    plt.savefig(f'plots/aminoacid_prop_types__legend.png')
    plt.savefig(f'plots/aminoacid_prop_types__legend.pdf')
    plt.close()

    handles = [(Patch(color=AA_TYPE_TO_COLOR[aa_type], label=aa_type)) for aa_type in AA_TYPE_TO_COLOR]
    plt.figure(figsize=(5, 5))
    plt.legend(handles=handles, loc='center', fontsize=14)
    plt.axis('off')
    plt.savefig(f'plots/aminoacid_family_colors__legend.png')
    plt.savefig(f'plots/aminoacid_family_colors__legend.pdf')
    plt.close()

    aa_colors = plt.get_cmap('tab20').colors
    handles = [(Line2D([0], [0], marker='o', ls='', color=aa_colors[i], alpha=0.75, label=AMINOACIDS[i])) for i in range(20)]
    plt.figure(figsize=(4, 7))
    plt.legend(handles=handles, loc='center', fontsize=14)
    plt.axis('off')
    plt.savefig(f'plots/aminoacid_individual_colors__legend.png')
    plt.savefig(f'plots/aminoacid_individual_colors__legend.pdf')
    plt.close()


    ## first things first: gather all the dfs and the correlations to the properties

    matrix_types = ['mean_pred_destab', 'mean_pred_stab', 'mean_pred_destab_symmetric', 'mean_pred_stab_symmetric']

    locations = ['all', 'surface', 'core']

    models = ['blosum62', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'neg_ddg', 'thermompnn', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st'] # in the order we want them for figures already

    compute_vmin_and_vmax_of_matrices_across_locations = False


    matrix_type_to_loc_to_model_to_df = {}
    matrix_type_to_loc_to_model_to_prop_to_correlation = {}

    for matrix_type in matrix_types:
        matrix_type_to_loc_to_model_to_df[matrix_type] = {}
        matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type] = {}

        for loc in locations:
            matrix_type_to_loc_to_model_to_df[matrix_type][loc] = {}
            matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc] = {}

            for model in models:
                model_df = get_model_df(model, matrix_type, loc)
                # if model == 'blosum62' and matrix_type.startswith('mean_pred_destab'):
                #     model_df = -model_df
                matrix_type_to_loc_to_model_to_df[matrix_type][loc][model] = model_df
                matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model] = {prop: robust_spearmanr(model_df,
                                                                                                                      -prop_to_df[prop],  # turn it back positive, it makes more sense!
                                                                                                                      exclude_diagonal=True) for prop in ALL_PROPS}
                
    ## barplot vs. aminoacid properties for pred_stab vs pred_destab

    fontsize = 18

    loc = 'all'

    for symmetric_str in ['', "_symmetric"]:

        nrows = 1
        ncols = 2
        figsize = (ncols * 4.75, nrows * 5)
        fig, axs = plt.subplots(figsize=figsize, ncols=ncols, nrows=nrows, sharex=True, sharey=True)

        for ax, matrix_type, correlation_explanation in zip(axs,
                                                            [f'mean_pred_destab{symmetric_str}', f'mean_pred_stab{symmetric_str}'],
                                                            [r'$M^{\mathrm{model}}_\mathbf{<\,0}$', r'$M^{\mathrm{model}}_\mathbf{>\,0}$']):
            
            os.makedirs(f'plots/{matrix_type}/{loc}/', exist_ok=True)

            all_means = []
            all_stddevs = []
            all_values = []

            models_curr = models[::-1] # reverse only because horizontal
            model_pretty_names = [MODEL_TO_PRETTY_NAME[model].replace('\n', '') for model in models_curr]

            for model in models_curr:

                means = []
                stddevs = []
                for prop_type in PROP_TYPES:
                    curr_corrs = []
                    for prop in PROP_TYPE_TO_PROPS[prop_type]:
                        curr_corrs.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model][prop][0])
                    means.append(np.mean(curr_corrs))
                    stddevs.append(np.std(curr_corrs))
                    all_values.append(np.array(curr_corrs))
                all_means.append(means)
                all_stddevs.append(stddevs)
            
            all_means = np.array(all_means)
            all_stddevs = np.array(all_stddevs)

            N, K = all_means.shape

            # Bar height and spacing
            bar_thickness = 0.3  # Height of individual bars
            group_spacing = 0.4  # Space between model groups
            y = np.arange(N) * (K * bar_thickness + group_spacing)  # Y positions for models

            # Plot each category's bars, shifting them within each group
            # for j in range(K):
            #     ax.barh(y + j * bar_height, all_means[:, j], height=bar_height, xerr=all_stddevs[:, j], 
            #             capsize=0, label=PROP_TYPES[j], color=PROP_TYPE_TO_COLOR[PROP_TYPES[j]], alpha=0.8)

            positions = []
            model_indices = []
            category_indices = []
            for i, yy in enumerate(y):
                for j in range(K):
                    positions.append(yy + j * bar_thickness)
                    category_indices.append(j)
                    model_indices.append(i)

            boxplots = ax.boxplot(all_values, vert=False, positions=positions, widths=bar_thickness, patch_artist=True, showfliers=False)

            for patch, median, whisker, cat_idx, model_idx in zip(boxplots['boxes'], boxplots['medians'], boxplots['whiskers'][::2], category_indices, model_indices):
                patch.set_facecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]]) # set box color
                patch.set_alpha(0.6)
                patch.set_edgecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])

                median.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])  # Set median color
                median.set_linewidth(1.5)  # Make median line thicker for better visibility

                whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])

            for i, whisker in enumerate(boxplots['whiskers']):
                cat_idx = category_indices[i // 2]  # Every two whiskers belong to the same category
                whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            

            for i, cap in enumerate(boxplots['caps']):
                cat_idx = category_indices[i // 2]  # Every two caps belong to the same category
                cap.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            
            # if horizontal:
            ax.axvline(0, ls='--', color='black')
            ax.grid(axis='x', ls='--', alpha=0.6)
            ax.set_yticks(y + (K-1) * bar_thickness / 2)  # Center ticks under groups
            ax.set_yticklabels(model_pretty_names)
            ax.set_xticks([-0.3, 0.0, 0.3, 0.6])
            ax.set_xlabel('Spearman r\nvs. ' + r'$M^{\text{prop}}$', fontsize=fontsize-1)

            ax.set_title(correlation_explanation, fontsize=fontsize+3)

            # ax.set_xlim([-0.25, 0.79])
            ax.tick_params(axis='y', labelsize=fontsize-2)
            ax.tick_params(axis='x', labelsize=fontsize-3)
        
        plt.tight_layout()
        plt.savefig(f'plots/mean_pred_stab{symmetric_str}/{loc}/stab_vs_destab{symmetric_str}_{loc}__comparison_all_models_vs_aminoacid_properties__horizontal.png')
        plt.savefig(f'plots/mean_pred_stab{symmetric_str}/{loc}/stab_vs_destab{symmetric_str}_{loc}__comparison_all_models_vs_aminoacid_properties__horizontal.pdf')
        plt.close()

    # exit(0)


    for matrix_type in matrix_types:

        fontsize = 16

        ## (1) compute spearman correlations between matrices
        
        for loc in locations:

            os.makedirs(f'plots/{matrix_type}/{loc}/', exist_ok=True)

            model_pretty_names = [MODEL_TO_PRETTY_NAME[model].replace('\n', '') for model in models]

            df_spearman_matrix = pd.DataFrame(index=models, columns=models)
            for i, model1 in enumerate(models):
                for j, model2 in enumerate(models):
                    if j < i:
                        corr, _ = robust_spearmanr(matrix_type_to_loc_to_model_to_df[matrix_type][loc][model1],
                                                matrix_type_to_loc_to_model_to_df[matrix_type][loc][model2],
                                                exclude_diagonal=True)
                        df_spearman_matrix.loc[model1, model2] = corr
                    else:
                        df_spearman_matrix.loc[model1, model2] = np.nan
            df_spearman_matrix = df_spearman_matrix.astype(float)

            spearman_heatmap(df_spearman_matrix, models_to_consider=models, outpath=f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__average_prediction_matrices__spearman_matrix.pdf', title='', fontsize=fontsize-1, figsize=(9, 8))



        orig_cmap = matplotlib.colormaps['RdBu']

        ## (3) put the matrices together in one figure, for convenience

        compute_vmin_and_vmax_of_matrices_across_locations = False

        for loc in locations:

            fig, axs = plt.subplots(4, 2, figsize=(4*2.15, 4*4))
            plt.subplots_adjust(wspace=0.15, hspace=0.3)  # only controls spacing between heatmap pairs

            # Iterate over heatmaps
            for i, model in enumerate(models):
                row = i // 2
                col = i % 2
                ax = axs[row, col]

                ## matrix as heatmap
                matrix = matrix_type_to_loc_to_model_to_df[matrix_type][loc][model].values

                if compute_vmin_and_vmax_of_matrices_across_locations:
                    ## get the vmin and vmax for all subsets (core, surface, and all)
                    ## stupid workaround but whattayagonnado?
                    mins, maxs = [], []
                    for loc_ in locations:
                        df = matrix_type_to_loc_to_model_to_df[matrix_type][loc_][model]
                        mins.append(np.nanmin(df.values))
                        maxs.append(np.nanmax(df.values))
                    vmin = np.min(mins)
                    vmax = np.max(maxs)
                else:
                    ## don't do the above, just use the min and max of the current matrix
                    vmin = np.nanmin(matrix)
                    vmax = np.nanmax(matrix)

                # Each heatmap spans two columns (data + colorbar)

                if matrix_type.startswith('mean_pred_stab') and model != 'blosum62': # all positive
                    cmap = 'Blues'
                elif matrix_type.startswith('mean_pred_destab') and model != 'blosum62': # all negative
                    cmap = 'Reds_r'
                else:
                    midpoint_shift = 1 - np.nanmax(matrix) / (np.nanmax(matrix) + np.abs(np.nanmin(matrix)))
                    cmap = shifted_color_map(orig_cmap, midpoint=midpoint_shift)

                im = ax.imshow(matrix, cmap=get_cmap(cmap), vmin=vmin, vmax=vmax)
                mark_nan_entries(ax, matrix)
                pos = ax.get_position()
                # Create colorbar axis very close to the heatmap (adjust the offset here)
                cax = fig.add_axes([
                    pos.x1 + 0.005,  # distance from heatmap (smaller → closer)
                    pos.y0,
                    0.015,           # width of colorbar
                    pos.height
                ])
                fig.colorbar(im, cax=cax)

                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=13)

                if col == 0:
                    ax.set_ylabel('wild-type amino-acid', fontsize=13)
                if row == 3:
                    ax.set_xlabel('mutant amino-acid', fontsize=13)

                ax.set_xticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                ax.set_yticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                for aa_i, aa in enumerate(AMINOACIDS):
                    plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
                    plt.setp(ax.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
        
            # left = 0.08
            # right = 0.95
            # top = 0.92
            # bottom = 0.08
            # fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

            # plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])

            plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__matrix_heatmaps.png', bbox_inches='tight', dpi=300)
            plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__matrix_heatmaps.pdf', bbox_inches='tight', dpi=300)
            plt.close()


        ## matrices togehter, but horizontally

        compute_vmin_and_vmax_of_matrices_across_locations = False

        for loc in locations:

            fig, axs = plt.subplots(2, 4, figsize=(4*4.68, 4*2))
            plt.subplots_adjust(wspace=0.2, hspace=0.3)  # only controls spacing between heatmap pairs

            # Iterate over heatmaps
            for i, model in enumerate(models):
                col = i // 2
                row = i % 2
                ax = axs[row, col]

                ## matrix as heatmap
                matrix = matrix_type_to_loc_to_model_to_df[matrix_type][loc][model].values

                if compute_vmin_and_vmax_of_matrices_across_locations:
                    ## get the vmin and vmax for all subsets (core, surface, and all)
                    ## stupid workaround but whattayagonnado?
                    mins, maxs = [], []
                    for loc_ in locations:
                        df = matrix_type_to_loc_to_model_to_df[matrix_type][loc_][model]
                        mins.append(np.nanmin(df.values))
                        maxs.append(np.nanmax(df.values))
                    vmin = np.min(mins)
                    vmax = np.max(maxs)
                else:
                    ## don't do the above, just use the min and max of the current matrix
                    vmin = np.nanmin(matrix)
                    vmax = np.nanmax(matrix)

                # Each heatmap spans two columns (data + colorbar)
                if matrix_type.startswith('mean_pred_stab') and model != 'blosum62': # all positive
                    cmap = 'Blues'
                elif matrix_type.startswith('mean_pred_destab') and model != 'blosum62': # all negative
                    cmap = 'Reds_r'
                else:
                    midpoint_shift = 1 - np.nanmax(matrix) / (np.nanmax(matrix) + np.abs(np.nanmin(matrix)))
                    cmap = shifted_color_map(orig_cmap, midpoint=midpoint_shift)

                im = ax.imshow(matrix, cmap=get_cmap(cmap), vmin=vmin, vmax=vmax)
                mark_nan_entries(ax, matrix)
                pos = ax.get_position()
                # Create colorbar axis very close to the heatmap (adjust the offset here)
                cax = fig.add_axes([
                    pos.x1 + 0.005,  # distance from heatmap (smaller → closer)
                    pos.y0,
                    0.008,           # width of colorbar
                    pos.height
                ])
                fig.colorbar(im, cax=cax)

                ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=14)

                if col == 0:
                    ax.set_ylabel('wild-type amino-acid', fontsize=13)
                if row == 1:
                    ax.set_xlabel('mutant amino-acid', fontsize=13)

                ax.set_xticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                ax.set_yticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                for aa_i, aa in enumerate(AMINOACIDS):
                    plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
                    plt.setp(ax.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
        
            # left = 0.08
            # right = 0.95
            # top = 0.92
            # bottom = 0.08
            # fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

            # plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])

            plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__matrix_heatmaps__horizontal.png', bbox_inches='tight', dpi=300)
            plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__matrix_heatmaps__horizontal.pdf', bbox_inches='tight', dpi=300)
            plt.close()

        
            print('done with matrices')
        

        ## now split the heatmaps by all/surface/core

        models_1 = ['neg_ddg', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred']
        models_2 = ['neg_ddg', 'thermompnn', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

        for part_str, curr_models in zip(['part_1', 'part_2'], [models_1, models_2]):

            fig, axs = plt.subplots(figsize=(4*3.1, 4*4), ncols=3, nrows=4)
            plt.subplots_adjust(wspace=0.01, hspace=0.3)  # only controls spacing between heatmap pairs

            for col, loc in enumerate(['all', 'surface', 'core']):
                for row, model in enumerate(curr_models):

                    ax = axs[row, col]

                    ## matrix as heatmap
                    matrix = matrix_type_to_loc_to_model_to_df[matrix_type][loc][model].values

                    ## get the vmin and vmax for all subsets (core, surface, and all)
                    ## stupid workaround but whattayagonnado?
                    mins, maxs = [], []
                    for loc_ in locations:
                        df = matrix_type_to_loc_to_model_to_df[matrix_type][loc_][model]
                        mins.append(np.nanmin(df.values))
                        maxs.append(np.nanmax(df.values))
                    vmin = np.min(mins)
                    vmax = np.max(maxs)

                    im = ax.imshow(matrix, cmap=get_cmap(cmap), vmin=vmin, vmax=vmax)
                    mark_nan_entries(ax, matrix)

                    ax.set_title(MODEL_TO_PRETTY_NAME[model], fontsize=13)

                    if col == 0:
                        ax.set_ylabel('wild-type amino-acid', fontsize=13)
                    if row == 3:
                        ax.set_xlabel('mutant amino-acid', fontsize=13)

                    ax.set_xticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                    ax.set_yticks(np.arange(20), list(AMINOACIDS), fontsize=10)
                    for aa_i, aa in enumerate(AMINOACIDS):
                        plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
                        plt.setp(ax.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
                    
                    ## add colorbar only next to the last plot
                    if col == 2:
                        pos = ax.get_position()
                        # Create colorbar axis very close to the heatmap (adjust the offset here)
                        cax = fig.add_axes([
                            pos.x1 + 0.005,  # distance from heatmap (smaller → closer)
                            pos.y0,
                            0.015,           # width of colorbar
                            pos.height
                        ])
                        fig.colorbar(im, cax=cax)
                    
                    ## add 'all' 'surface' 'core' text above first heatmap, in the center
                    if row == 0:
                        pos = ax.get_position()
                        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + 0.035, loc, fontsize=21, ha='center', va='center')
            
            # left = 0.08
            # right = 0.95
            # top = 0.92
            # bottom = 0.08
            # fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

            # plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])

            plt.savefig(f'plots/{matrix_type}/{matrix_type}__matrix_heatmaps__by_loc__{part_str}.png', bbox_inches='tight', dpi=300)
            plt.savefig(f'plots/{matrix_type}/{matrix_type}__matrix_heatmaps__by_loc__{part_str}.pdf', bbox_inches='tight', dpi=300)
            plt.close()



        ## barplot vs. aminoacid properties across all/core/surface, horizontal
        loc_to_hatch = {
            'all': '',
            'surface': '',
            'core': ''
        }

        significance_results = {}

        nrows = 1
        ncols = len(locations)
        figsize = (ncols * 4, nrows * 5)
        fig, axs = plt.subplots(figsize=figsize, ncols=ncols, nrows=nrows, sharex=True, sharey=True)

        for ax, loc in zip(axs, ['all', 'surface', 'core']):

            all_means = []
            all_stddevs = []
            all_values = []

            models_curr = models[::-1] # reverse only beause horizontal
            model_pretty_names = [MODEL_TO_PRETTY_NAME[model].replace('\n', '') for model in models_curr]

            for model in models_curr:

                means = []
                stddevs = []
                for prop_type in PROP_TYPES:
                    curr_corrs = []
                    for prop in PROP_TYPE_TO_PROPS[prop_type]:
                        curr_corrs.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model][prop][0])
                    means.append(np.mean(curr_corrs))
                    stddevs.append(np.std(curr_corrs))
                    all_values.append(np.array(curr_corrs))
                all_means.append(means)
                all_stddevs.append(stddevs)
            
            all_means = np.array(all_means)
            all_stddevs = np.array(all_stddevs)

            # compute significance results -- two-tailed t-test
            all_values = np.array(all_values, dtype=object)
            from scipy.stats import ttest_ind
            significance_results[loc] = {}
            for i in range(len(models_curr)):
                significance_results[loc][models_curr[i]] = {}
                for j in range(i+1, len(models_curr)):
                    significance_results[loc][models_curr[i]][models_curr[j]] = {}
                    for k in range(len(PROP_TYPES)):
                        tstat, pval = ttest_ind(all_values[i * len(PROP_TYPES) + k], all_values[j * len(PROP_TYPES) + k], equal_var=False)
                        # print(f'{pval < 0.05}\t{loc}\t{models_curr[i]}\t{models_curr[j]}\t{PROP_TYPES[k]}\t{pval:.3e}')
                        significance_results[loc][models_curr[i]][models_curr[j]][PROP_TYPES[k]] = (bool(pval < 0.05), pval)

            # multiple testing correction
            from statsmodels.stats.multitest import multipletests
            pvalues = {}
            for k in range(len(PROP_TYPES)):
                pvalues[PROP_TYPES[k]] = []
                for i in range(len(models_curr)):
                    for j in range(i+1, len(models_curr)):
                        pvalues[PROP_TYPES[k]].append(significance_results[loc][models_curr[i]][models_curr[j]][PROP_TYPES[k]][1])
            
            for k in range(len(PROP_TYPES)):
                prop = PROP_TYPES[k]
                reject, pvals_corrected, alphacSidak, alphacBonf = multipletests(pvalues[prop], alpha=0.05, method='holm')
                idx = 0
                for i in range(len(models_curr)):
                    for j in range(i+1, len(models_curr)):
                        significance_results[loc][models_curr[i]][models_curr[j]][prop] = (bool(reject[idx]), pvals_corrected[idx])
                        idx += 1

            N, K = all_means.shape

            # Bar height and spacing
            bar_thickness = 0.3  # Height of individual bars
            group_spacing = 0.4  # Space between model groups
            y = np.arange(N) * (K * bar_thickness + group_spacing)  # Y positions for models

            # Plot each category's bars, shifting them within each group
            # for j in range(K):
            #     ax.barh(y + j * bar_height, all_means[:, j], height=bar_height, xerr=all_stddevs[:, j], 
            #             capsize=0, label=PROP_TYPES[j], color=PROP_TYPE_TO_COLOR[PROP_TYPES[j]], alpha=0.8)

            positions = []
            model_indices = []
            category_indices = []
            for i, yy in enumerate(y):
                for j in range(K):
                    positions.append(yy + j * bar_thickness)
                    category_indices.append(j)
                    model_indices.append(i)

            boxplots = ax.boxplot(all_values, vert=False, positions=positions, widths=bar_thickness, patch_artist=True, showfliers=False)

            for patch, median, whisker, cat_idx, model_idx in zip(boxplots['boxes'], boxplots['medians'], boxplots['whiskers'][::2], category_indices, model_indices):
                patch.set_facecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]]) # set box color
                patch.set_alpha(0.6)
                patch.set_edgecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
                patch.set_hatch(loc_to_hatch[loc])

                median.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])  # Set median color
                median.set_linewidth(1.5)  # Make median line thicker for better visibility

                whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])

            for i, whisker in enumerate(boxplots['whiskers']):
                cat_idx = category_indices[i // 2]  # Every two whiskers belong to the same category
                whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            

            for i, cap in enumerate(boxplots['caps']):
                cat_idx = category_indices[i // 2]  # Every two caps belong to the same category
                cap.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            
            # if horizontal:
            ax.axvline(0, ls='--', color='black')
            ax.grid(axis='x', ls='--', alpha=0.6)
            ax.set_yticks(y + (K-1) * bar_thickness / 2)  # Center ticks under groups
            ax.set_yticklabels(model_pretty_names)
            # ax.set_xticks([0.0, 0.2, 0.4, 0.6])
            if loc == 'surface':
                ax.set_xlabel('Spearman r \n' + get_m_model_label(matrix_type) +  r' vs. $M^{prop}$', fontsize=fontsize)
            # ax.set_xlim([-0.25, 0.79])
            ax.tick_params(axis='y', labelsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize-2)
            ax.set_title(loc, fontsize=fontsize)
        
        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__horizontal.png')
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__horizontal.pdf')
        plt.close()

        # save significance results
        import json
        correction = '__holm_within' ## must match the code above
        with open(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__significance_results{correction}.json', 'w+') as f:
            json.dump(significance_results, f, indent=4)
        

        ## plot the significance matrices!
        prop_type_to_matrix = {}

        for loc in ['all', 'core', 'surface']:

            prop_type_to_matrix[loc] = {}
            for prop_type in PROP_TYPES:
                prop_type_to_matrix[loc][prop_type] = np.full((len(models), len(models)), np.nan)

                for model1 in significance_results[loc]:
                    if model1 not in models: continue
                    for model2 in significance_results[loc][model1]:
                        if model2 not in models: continue
                        i = models.index(model1)
                        j = models.index(model2)

                        pval = significance_results[loc][model1][model2][prop_type][1]
                        prop_type_to_matrix[loc][prop_type][i, j] = pval
            
        # plot matrices
        ncols = len(PROP_TYPES)
        nrows = 1 # len(prop_type_to_matrix)
        figsize = (4.5 * ncols, 5.5 * nrows)
        fig, axs = plt.subplots(figsize=figsize, nrows=nrows, ncols=ncols, sharex=True, sharey=True)

        # define bucketed colormap
        bounds = [0, 0.01, 0.05, 1.0]  
        colors = ["green", "yellow", "lightgrey"]  
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bounds, cmap.N)

        loc = 'all'

        for col, prop_type in enumerate(PROP_TYPES):
            ax = axs[row, col] if nrows > 1 else axs[col]
            matrix = prop_type_to_matrix[loc][prop_type]

            im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=0.05)

            # Show all ticks and label them with the respective list entries
            ax.set_xticks(np.arange(len(models)), labels=[MODEL_TO_PRETTY_NAME[m] for m in models], rotation=70, ha='right', fontsize=11.5)
            ax.set_yticks(np.arange(len(models)), labels=[MODEL_TO_PRETTY_NAME[m] for m in models], fontsize=11.5)

            # Loop over data dimensions and create text annotations.
            for i in range(len(models)):
                for j in range(len(models)):
                    pval = matrix[i, j]
                    if not np.isnan(pval):
                        text = f'{pval:.2f}'
                        ax.text(j, i, text, ha='center', va='center', color='black', fontsize=9)

            ax.set_title(f'{prop_type}', fontsize=16)
            
        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__significance_matrices_all_models_vs_aminoacid_properties{correction}.png', bbox_inches='tight', dpi=300)
        plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__significance_matrices_all_models_vs_aminoacid_properties{correction}.pdf', bbox_inches='tight', dpi=300)
        plt.close()


        ## plot the significance matrices, stratified by location (all/core/surface)
        ncols = len(PROP_TYPES)
        nrows = len(prop_type_to_matrix)
        figsize = (4.5 * ncols, 5.5 * nrows)
        fig, axs = plt.subplots(figsize=figsize, nrows=nrows, ncols=ncols, sharex=True, sharey=True)

        for row, loc in enumerate(['all', 'core', 'surface']):
            for col, prop_type in enumerate(PROP_TYPES):
                ax = axs[row, col] if nrows > 1 else axs[col]
                matrix = prop_type_to_matrix[loc][prop_type]

                im = ax.imshow(matrix, cmap=cmap, norm=norm) #, vmin=0.0, vmax=0.05)

                # Show all ticks and label them with the respective list entries
                ax.set_xticks(np.arange(len(models)), labels=[MODEL_TO_PRETTY_NAME[m] for m in models], rotation=60, ha='right', fontsize=11.5)
                ax.set_yticks(np.arange(len(models)), labels=[MODEL_TO_PRETTY_NAME[m] for m in models], fontsize=11.5)

                # Loop over data dimensions and create text annotations.
                for i in range(len(models)):
                    for j in range(len(models)):
                        pval = matrix[i, j]
                        if not np.isnan(pval):
                            text = f'{pval:.2f}'
                            ax.text(j, i, text, ha='center', va='center', color='black', fontsize=9)

                ax.set_title(f'{loc} - {prop_type}', fontsize=16)

        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__significance_matrices_all_models_vs_aminoacid_properties__stratified{correction}.png')
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__significance_matrices_all_models_vs_aminoacid_properties__stratified{correction}.pdf')
        plt.close()


        ## compute and plot significance between surface and core for each model and property type
        significance_results_surface_vs_core = {}
        for model in models:
            significance_results_surface_vs_core[model] = {}
            for prop_type in PROP_TYPES:
                curr_corrs_surface = []
                curr_corrs_core = []
                for prop in PROP_TYPE_TO_PROPS[prop_type]:
                    curr_corrs_surface.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type]['surface'][model][prop][0])
                    curr_corrs_core.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type]['core'][model][prop][0])

                tstat, pval = ttest_ind(curr_corrs_surface, curr_corrs_core, equal_var=False)
                significance_results_surface_vs_core[model][prop_type] = (bool(pval < 0.05), pval)
            # multiple testing correction
        from statsmodels.stats.multitest import multipletests
        pvalues = []
        for model in models:
            for prop_type in PROP_TYPES:
                pvalues.append(significance_results_surface_vs_core[model][prop_type][1])
        reject, pvals_corrected, alphacSidak, alphacBonf = multipletests(pvalues, alpha=0.05, method='holm')
        idx = 0
        for model in models:
            for prop_type in PROP_TYPES:
                significance_results_surface_vs_core[model][prop_type] = (bool(reject[idx]), pvals_corrected[idx])
                idx += 1
        # save significance results
        import json
        correction = '__holm_across_models_and_property_types' ## must match the code above
        with open(f'plots/{matrix_type}/{matrix_type}__comparison_surface_vs_core_all_models_vs_aminoacid_properties__significance_results{correction}.json', 'w+') as f:
            json.dump(significance_results_surface_vs_core, f, indent=4)

        # plot significance matrix in a single model x prop_type matrix
        figsize = (5.0 * len(PROP_TYPES), 5.0)
        plt.figure(figsize=figsize)
        ax = plt.gca()
        matrix = np.full((len(models), len(PROP_TYPES)), np.nan)
        for i, model in enumerate(models):
            for j, prop_type in enumerate(PROP_TYPES):
                pval = significance_results_surface_vs_core[model][prop_type][1]
                matrix[i, j] = pval
        im = ax.imshow(matrix, cmap=cmap, norm=norm) #, vmin=0.0, vmax=0.05)
        # Show all ticks and label them with the respective list entries
        ax.set_xticks(np.arange(len(PROP_TYPES)), labels=PROP_TYPES, rotation=60, ha='right', fontsize=12)
        # ax.set_yticks(np.arange(len(models)), labels=[MODEL_TO_PRETTY_NAME[m].replace('\n', '') for m in models], fontsize=13)
        ax.set_yticks(np.arange(len(models)), labels=['' for m in models], fontsize=13)
        # ax.set_yticks([])
        # Loop over data dimensions and create text annotations.
        for i in range(len(models)):
            for j in range(len(PROP_TYPES)):
                pval = matrix[i, j]
                if not np.isnan(pval):
                    text = f'{pval:.2f}'
                    ax.text(j, i, text, ha='center', va='center', color='black', fontsize=9)
        ax.set_title(f'surface vs. core\np-values', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__significance_matrix_surface_vs_core_all_models_vs_aminoacid_properties{correction}.png')
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__significance_matrix_surface_vs_core_all_models_vs_aminoacid_properties{correction}.pdf')
        plt.close()


        ## horizontal barplot, but only across all sites

        fontsize = 18

        figsize = (10, 5)
        plt.figure(figsize=figsize)
        ax = plt.gca()

        loc = 'all'

        all_means = []
        all_stddevs = []
        all_values = []

        # models = matrix_origin_to_models[f'{base_matrix_origin}/{loc}']
        curr_models = models[::-1]
        model_pretty_names = [MODEL_TO_PRETTY_NAME[model].replace('\n', ' ') for model in curr_models]


        for model in models_curr:

            means = []
            stddevs = []
            for prop_type in PROP_TYPES:
                curr_corrs = []
                for prop in PROP_TYPE_TO_PROPS[prop_type]:
                    curr_corrs.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model][prop][0])
                means.append(np.mean(curr_corrs))
                stddevs.append(np.std(curr_corrs))
                all_values.append(np.array(curr_corrs))
            all_means.append(means)
            all_stddevs.append(stddevs)
        all_means = np.array(all_means)
        all_stddevs = np.array(all_stddevs)

        N, K = all_means.shape

        # Bar height and spacing
        bar_thickness = 0.3  # Height of individual bars
        group_spacing = 0.4  # Space between model groups
        y = np.arange(N) * (K * bar_thickness + group_spacing)  # Y positions for models

        # Plot each category's bars, shifting them within each group
        # for j in range(K):
        #     ax.barh(y + j * bar_height, all_means[:, j], height=bar_height, xerr=all_stddevs[:, j], 
        #             capsize=0, label=PROP_TYPES[j], color=PROP_TYPE_TO_COLOR[PROP_TYPES[j]], alpha=0.8)

        positions = []
        model_indices = []
        category_indices = []
        for i, yy in enumerate(y):
            for j in range(K):
                positions.append(yy + j * bar_thickness)
                category_indices.append(j)
                model_indices.append(i)

        boxplots = ax.boxplot(all_values, vert=False, positions=positions, widths=bar_thickness, patch_artist=True, showfliers=False)

        for patch, median, whisker, cat_idx, model_idx in zip(boxplots['boxes'], boxplots['medians'], boxplots['whiskers'][::2], category_indices, model_indices):
            patch.set_facecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]]) # set box color
            patch.set_alpha(0.6)
            patch.set_edgecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            patch.set_hatch(loc_to_hatch[loc])

            median.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])  # Set median color
            median.set_linewidth(1.5)  # Make median line thicker for better visibility

            whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])

        for i, whisker in enumerate(boxplots['whiskers']):
            cat_idx = category_indices[i // 2]  # Every two whiskers belong to the same category
            whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
        

        for i, cap in enumerate(boxplots['caps']):
            cat_idx = category_indices[i // 2]  # Every two caps belong to the same category
            cap.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
        
        # if horizontal:
        ax.axvline(0, ls='--', color='black')
        ax.grid(axis='x', ls='--', alpha=0.6)
        ax.set_yticks(y + (K-1) * bar_thickness / 2)  # Center ticks under groups
        ax.set_yticklabels(model_pretty_names)
        # ax.set_xticks([0.0, 0.2, 0.4, 0.6])
        ax.set_xlabel('Spearman r \n' + get_m_model_label(matrix_type) + r' vs. $M^{prop}$', fontsize=fontsize)
        # ax.set_xlim([-0.25, 0.79])
        ax.tick_params(axis='y', labelsize=fontsize)
        ax.tick_params(axis='x', labelsize=fontsize-2)
        # ax.set_title(loc, fontsize=fontsize)

        # ax.set_xlim([ax.get_xlim()[0], 1.4]) # to make some whitespace for significance bars
        
        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__horizontal__all_only.png')
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__horizontal__all_only.pdf')
        plt.close()
        

        
        ## same, but vertical
        figsize = (7, 10)
        plt.figure(figsize=figsize)
        ax = plt.gca()

        loc = 'all'

        all_means = []
        all_stddevs = []
        all_values = []

        model_pretty_names = [MODEL_TO_PRETTY_NAME[model].replace('\n', ' ') for model in models]

        for model in models:

            means = []
            stddevs = []
            for prop_type in PROP_TYPES:
                curr_corrs = []
                for prop in PROP_TYPE_TO_PROPS[prop_type]:
                    curr_corrs.append(matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model][prop][0])
                means.append(np.mean(curr_corrs))
                stddevs.append(np.std(curr_corrs))
                all_values.append(np.array(curr_corrs))
            all_means.append(means)
            all_stddevs.append(stddevs)
        all_means = np.array(all_means)
        all_stddevs = np.array(all_stddevs)
            

        N, K = all_means.shape

        # Bar height and spacing
        bar_thickness = 0.3  # Height of individual bars
        group_spacing = 0.4  # Space between model groups
        y = np.arange(N) * (K * bar_thickness + group_spacing)  # Y positions for models

        # Plot each category's bars, shifting them within each group
        # for j in range(K):
        #     ax.barh(y + j * bar_height, all_means[:, j], height=bar_height, xerr=all_stddevs[:, j], 
        #             capsize=0, label=PROP_TYPES[j], color=PROP_TYPE_TO_COLOR[PROP_TYPES[j]], alpha=0.8)

        positions = []
        model_indices = []
        category_indices = []
        for i, yy in enumerate(y):
            for j in range(K):
                positions.append(yy + j * bar_thickness)
                category_indices.append(j)
                model_indices.append(i)

        boxplots = ax.boxplot(all_values, vert=True, positions=positions, widths=bar_thickness, patch_artist=True, showfliers=False)

        for patch, median, whisker, cat_idx, model_idx in zip(boxplots['boxes'], boxplots['medians'], boxplots['whiskers'][::2], category_indices, model_indices):
            patch.set_facecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]]) # set box color
            patch.set_alpha(0.6)
            patch.set_edgecolor(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
            patch.set_hatch(loc_to_hatch[loc])

            median.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])  # Set median color
            median.set_linewidth(1.5)  # Make median line thicker for better visibility

            whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])

        for i, whisker in enumerate(boxplots['whiskers']):
            cat_idx = category_indices[i // 2]  # Every two whiskers belong to the same category
            whisker.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
        

        for i, cap in enumerate(boxplots['caps']):
            cat_idx = category_indices[i // 2]  # Every two caps belong to the same category
            cap.set_color(PROP_TYPE_TO_COLOR[PROP_TYPES[cat_idx]])
        
        # if horizontal:
        ax.axhline(0, ls='--', color='black')
        ax.grid(axis='y', ls='--', alpha=0.6)
        ax.set_xticks(y + (K-1) * bar_thickness / 2)  # Center ticks under groups
        ax.set_xticklabels(model_pretty_names, rotation=70, ha='right')
        # ax.set_xticks([0.0, 0.2, 0.4, 0.6])
        ax.set_ylabel('Spearman r \n' + get_m_model_label(matrix_type) + r' vs. $M^{prop}$', fontsize=fontsize+2)
        # ax.set_ylim([-0.19, 0.79])
        # horizontal align the x tick params to the right, rotated 70 degrees
        ax.tick_params(axis='x', labelsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)
        # ax.set_title(loc, fontsize=fontsize)

        # ax.set_xlim([ax.get_xlim()[0], 1.4]) # to make some whitespace for significance bars
        
        plt.tight_layout()
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__vertical__all_only.png')
        plt.savefig(f'plots/{matrix_type}/{matrix_type}__comparison_all_models_vs_aminoacid_properties__vertical__all_only.pdf')
        plt.close()
    

        ## scatterplots of individual correlations to properties

        models_1 = ['neg_ddg', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred']
        models_2 = ['neg_ddg', 'thermompnn', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

        for loc in locations:

            for part_str, curr_models in zip(['part_1', 'part_2'], [models_1, models_2]):

                ## get sorting indiices, based on neg_ddg
                sorting_indices = {}
                sr_tuples = {'hydrophobic': [], 'steric': [], 'electronic': []}
                for prop_type in PROP_TYPES:
                    for prop in PROP_TYPE_TO_PROPS[prop_type]:
                        sr, sr_pval = matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc]['neg_ddg'][prop]
                        sr_tuples[prop_type].append((prop[1:], sr, sr_pval))
                
                    sorting_indices[prop_type] = np.argsort([-x[1] for x in sr_tuples[prop_type]])
                
                fontsize = 16
                fig, axs = plt.subplots(figsize=(20, 16), ncols=1, nrows=4, sharey=True)

                for row, model in enumerate(curr_models):
                    ax = axs[row]

                    sr_tuples = {'hydrophobic': [], 'steric': [], 'electronic': []}
                    for prop_type in PROP_TYPES:
                        for prop in PROP_TYPE_TO_PROPS[prop_type]:
                            sr, sr_pval = matrix_type_to_loc_to_model_to_prop_to_correlation[matrix_type][loc][model][prop]
                            sr_tuples[prop_type].append((prop[1:], sr, sr_pval))
                                    
                    # plot the spearmanr values, with properties on the x-axis, sorted by spearmanr value within each property type
                    xticks = []
                    xticks_labels = []
                    start = 0
                    for prop_type in PROP_TYPES:

                        # sr_tuples[prop_type].sort(key=lambda x: x[1], reverse=True)
                        sr_tuples[prop_type] = [sr_tuples[prop_type][i] for i in sorting_indices[prop_type]]

                        props, srs, pvals = zip(*sr_tuples[prop_type])
                        ax.scatter(range(start, start+len(props)), srs, label=prop_type, color=PROP_TYPE_TO_COLOR[prop_type])
                        xticks += range(start, start+len(props))
                        xticks_labels += props
                        start += len(props)
                        # for i, (prop, sr, pval) in enumerate(sr_tuples[prop_type]):
                        #     plt.annotate(f'{prop} ({sr:.2f})', xy=(i, sr), xytext=(i, sr + 0.05), ha='center', fontsize=8)

                    # ax.set_ylim((-0.2, 0.8))
                    ax.axhline(y=0, color='k', linestyle='--')
                    ax.set_xlabel('Property ID', fontsize=fontsize+3)
                    ax.set_ylabel('Spearman r \n' + get_m_model_label(matrix_type) + r' vs. $M^{prop}$', fontsize=fontsize+2)
                    # plt.title(f'{MODEL_TO_PRETTY_NAME[model]} - {loc}', fontsize=fontsize)
                    ax.set_title(MODEL_TO_PRETTY_NAME[model].replace('\n', ''), fontsize=fontsize+6)
                    ax.set_xticks(xticks, xticks_labels, rotation=0, fontsize=fontsize)
                    # ax.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], fontsize=fontsize)
                    ax.tick_params(axis='y', labelsize=fontsize)
                    ax.grid(ls='--', alpha=0.5)
                    ax.legend(loc='upper right', fontsize=fontsize)

                plt.tight_layout()
                plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__all_property_correlations__{part_str}.pdf', bbox_inches='tight', dpi=300)
                plt.savefig(f'plots/{matrix_type}/{loc}/{matrix_type}_{loc}__all_property_correlations__{part_str}.png', bbox_inches='tight', dpi=300)        
                plt.close()




