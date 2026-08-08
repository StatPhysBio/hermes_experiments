
'''
Heatmaps of the average prediction matrices, laid out as N_models x N_locations.

Same visual conventions as plot_matrices.py (diverging RdBu with white at zero, amino-acids
colored by type), except that the color scale is shared by all locations of the same model,
and the colorbar for it is drawn only once, to the right of the rightmost heatmap of the row.
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_matrices import (AMINOACIDS, AA_TO_COLOR, AA_TYPE_TO_COLOR,
                           title, diverging_cmap_and_limits)
from property_importance_analysis import get_model_df

LOCATIONS = ['all', 'core', 'surface']

LOC_TO_PRETTY_NAME = {
    'all': 'all',
    'core': 'core',
    'surface': 'surface',
    'in_between': 'in between',
}

## the models are split over two figures
MODEL_SETS = [
    ['neg_ddg',
     'proteinmpnn_v_48_030',
     'hermes_py_050',
     'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'],

    ['neg_ddg',
     'thermompnn',
     'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
     'hermes_py_050_ft_mega_thermompnn_ddg_st'],
]


def plot_heatmap(ax, matrix_df, cmap, vmin, vmax, tick_fontsize=18):
    '''One heatmap, on a color scale decided by the caller (it is shared across the row).'''

    im = ax.imshow(matrix_df.values, cmap=cmap.with_extremes(bad='lightgray'), vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(20), list(AMINOACIDS), fontsize=tick_fontsize)
    ax.set_yticks(np.arange(20), list(AMINOACIDS), fontsize=tick_fontsize)
    for aa_i, aa in enumerate(AMINOACIDS):
        plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        plt.setp(ax.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])

    return im


def plot_model_by_location_grid(models, matrix_type, flip_sign, outpath, locations=LOCATIONS,
                                symmetric=True, fontsize=34, tick_fontsize=19, legend_fontsize=26):
    '''One figure: a row per model, a column per location, one shared colorbar per row.'''

    ## rows are models, columns are locations
    model_to_loc_to_df = {}
    for model in models:
        model_to_loc_to_df[model] = {}
        for loc in locations:
            df = get_model_df(model, matrix_type=matrix_type, loc=loc)
            if flip_sign:
                df = -df
            model_to_loc_to_df[model][loc] = df

    n_rows, n_cols = len(models), len(locations)

    ## the panels are square, so the figure is sized such that they are (just about) limited by
    ## the width of their cell: any leftover would otherwise show up as extra horizontal spacing
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(6.7 * n_cols, 6.6 * n_rows), squeeze=False)
    ## the left margin has to hold the model labels *and*, outside of them, 'wild-type amino-acid'
    fig.subplots_adjust(left=0.13, right=0.93, top=0.94, bottom=0.09, wspace=0.14, hspace=0.18)

    for row, model in enumerate(models):

        ## the color scale is shared by all locations of this model, so it is computed
        ## from all of them at once
        all_values = np.concatenate([model_to_loc_to_df[model][loc].values.ravel() for loc in locations])
        cmap, vmin, vmax = diverging_cmap_and_limits(all_values, symmetric=symmetric)

        for col, loc in enumerate(locations):
            ax = axs[row, col]
            im = plot_heatmap(ax, model_to_loc_to_df[model][loc], cmap, vmin, vmax,
                              tick_fontsize=tick_fontsize)

            if row == 0:
                ax.set_title(LOC_TO_PRETTY_NAME.get(loc, loc), fontsize=fontsize, pad=12)
            if col == 0:
                ax.set_ylabel(title(model), fontsize=fontsize, labelpad=12)

            ## single colorbar per row, to the right of the rightmost heatmap
            if col == n_cols - 1:
                cax = ax.inset_axes([1.06, 0.0, 0.055, 1.0])
                cbar = fig.colorbar(im, cax=cax)
                cbar.ax.tick_params(labelsize=tick_fontsize)

    fig.supxlabel('mutant amino-acid', fontsize=fontsize, y=0.045)
    fig.supylabel('wild-type amino-acid', fontsize=fontsize, x=0.012)

    ## legend of amino-acid types, single row at the bottom of the figure
    handles = [Patch(facecolor=color, label=aa_type) for aa_type, color in AA_TYPE_TO_COLOR.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=len(handles), frameon=False, fontsize=legend_fontsize,
               handlelength=1.4, handletextpad=0.6, columnspacing=2.5)

    plt.savefig(f'{outpath}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{outpath}.pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved {outpath}.png and {outpath}.pdf')


if __name__ == '__main__':

    ## matrices are loaded with paths relative to this script's directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    for matrix_type, flip_sign in [('mean_pred_destab', True),
                                   ('mean_pred_stab', False),
                                   ('mean_all', False)]:

        for set_i, models in enumerate(MODEL_SETS):
            plot_model_by_location_grid(
                models, matrix_type, flip_sign,
                outpath=f'heatmap_grid_by_location__{matrix_type}__set{set_i + 1}')
