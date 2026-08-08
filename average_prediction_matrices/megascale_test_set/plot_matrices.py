
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from property_importance_analysis import get_model_df, AMINOACIDS

MODEL_TO_PRETTY_NAME = {
    'blosum62': 'BLOSUM62',
    'neg_ddg': r'$-\Delta \Delta G$ in Megascale',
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
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50 + Megascale',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',
}


def pretty(model):
    '''Display name for a model; falls back to the raw key if not in the map.'''
    return MODEL_TO_PRETTY_NAME.get(model, model)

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


## titles are placed on top of fairly narrow heatmaps, so break the longer names over multiple lines
MODEL_TO_TITLE = {
    'thermompnn': 'ThermoMPNN\n(+ Megascale)',
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50' + '\n+ Megascale',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50' + '\n+ Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50' + '\n+ Megascale',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00' + '\n+ Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00' + '\n+ Megascale',
}


def title(model):
    '''Display name for a model, possibly broken over several lines so it fits on top of a heatmap.'''
    return MODEL_TO_TITLE.get(model, pretty(model))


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


def diverging_cmap_and_limits(matrix, orig_cmap='RdBu', symmetric=True):
    '''
    Diverging colormap (red for negative, blue for positive) with white sitting exactly at zero.

    With symmetric=True the limits are made symmetric around zero, vmin/vmax = -/+ max(|values|),
    so that the colormap is used unshifted and equal magnitudes of either sign -- within a panel
    and across panels -- get equally intense colors.

    With symmetric=False the limits are the raw min/max of the matrix and the midpoint of the
    colormap is instead shifted to wherever zero falls within them, as in
    plot_matrices_and_violinplots__mean_all.py. Zero is still white, but the color intensity is
    not comparable between the two sides of zero.
    '''
    vmin, vmax = np.nanmin(matrix), np.nanmax(matrix)

    if symmetric:
        vabs = max(np.abs(vmin), np.abs(vmax))
        return get_cmap(orig_cmap), -vabs, vabs

    ## fraction of the value range that lies below zero; equals the
    ## 1 - vmax / (vmax + |vmin|) of the reference script whenever vmin < 0 < vmax
    midpoint_shift = np.clip((0.0 - vmin) / (vmax - vmin), 0.0, 1.0)

    if midpoint_shift >= 1.0: # all negative, only the red half of the colormap is used
        return get_cmap('Reds_r'), vmin, vmax
    if midpoint_shift <= 0.0: # all positive, only the blue half of the colormap is used
        return get_cmap('Blues'), vmin, vmax

    ## don't let a tiny tail on one side of zero reach the darkest end of the colormap
    start = 0.06 if midpoint_shift < 0.05 else 0.0
    stop = 0.94 if midpoint_shift > 0.95 else 1.0

    return shifted_color_map(get_cmap(orig_cmap), start=start, midpoint=midpoint_shift, stop=stop), vmin, vmax


def plot_heatmap(ax, matrix_df, model, cmap='RdBu', symmetric=True, fontsize=27, tick_fontsize=21,
                 show_ylabel=False, show_xlabel=False):
    '''One heatmap, with its own colorbar right next to it and amino-acids colored by type.'''

    matrix = matrix_df.values

    cmap, vmin, vmax = diverging_cmap_and_limits(matrix, orig_cmap=cmap, symmetric=symmetric)

    im = ax.imshow(matrix, cmap=cmap.with_extremes(bad='lightgray'), vmin=vmin, vmax=vmax)

    ## colorbar glued to the right of this heatmap; inset axes track the axes box,
    ## which for imshow shrinks to keep the cells square
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cbar = ax.figure.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=tick_fontsize)

    ax.set_title(title(model), fontsize=fontsize, pad=10)

    if show_ylabel:
        ax.set_ylabel('wild-type amino-acid', fontsize=fontsize)
    if show_xlabel:
        ax.set_xlabel('mutant amino-acid', fontsize=fontsize)

    ax.set_xticks(np.arange(20), list(AMINOACIDS), fontsize=tick_fontsize)
    ax.set_yticks(np.arange(20), list(AMINOACIDS), fontsize=tick_fontsize)
    for aa_i, aa in enumerate(AMINOACIDS):
        plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        plt.setp(ax.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])

    return im


if __name__ == '__main__':

    from matplotlib.patches import Patch

    ## matrices are loaded with paths relative to this script's directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    model_leftmost_centered = 'neg_ddg'
    models_right_top_row = ['proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred']
    models_right_bottom_row = ['thermompnn', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

    for matrix_type, flip_sign, loc in [('mean_pred_destab', True, 'all'),
                                        ('mean_pred_stab', False, 'all'),
                                        ('mean_all', False, 'all'),
                                        ('mean_all', False, 'core'),
                                        ('mean_all', False, 'surface')]:

        all_models = [model_leftmost_centered] + models_right_top_row + models_right_bottom_row
        model_to_df = {}
        for model in all_models:
            df = get_model_df(model, matrix_type=matrix_type, loc=loc)
            if flip_sign:
                df = -df
            model_to_df[model] = df

        fig = plt.figure(figsize=(30, 15.5))

        ## 4 rows of half-height so that the leftmost panel (spanning rows 1-2) is vertically
        ## centered with respect to the two rows of the three rightmost columns
        gs = fig.add_gridspec(4, 4, wspace=0.42, hspace=0.85,
                            left=0.05, right=0.97, top=0.92, bottom=0.14)

        ## leftmost column: single, vertically centered heatmap
        ax = fig.add_subplot(gs[1:3, 0])
        plot_heatmap(ax, model_to_df[model_leftmost_centered], model_leftmost_centered,
                    show_ylabel=True, show_xlabel=True)

        ## three rightmost columns, two rows
        for row, models in enumerate([models_right_top_row, models_right_bottom_row]):
            for col, model in enumerate(models):
                ax = fig.add_subplot(gs[2*row:2*row+2, col+1])
                plot_heatmap(ax, model_to_df[model], model,
                            show_ylabel=(col == 0), show_xlabel=(row == 1))

        ## legend of amino-acid types, single row at the bottom of the figure
        handles = [Patch(facecolor=color, label=aa_type) for aa_type, color in AA_TYPE_TO_COLOR.items()]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005),
                ncol=len(handles), frameon=False, fontsize=27,
                handlelength=1.4, handletextpad=0.6, columnspacing=2.5)

        outpath = f'heatmap_grid__{matrix_type}_{loc}'
        plt.savefig(f'{outpath}.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{outpath}.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        print(f'Saved {outpath}.png and {outpath}.pdf')

