
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

ind_to_ol_property = 'GPCAVILMFYWSTNQRHKDE'
ol_to_ind_property = {ol: i for i, ol in enumerate(ind_to_ol_property)}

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

special_cases = gray
hydrophobic = orange
polar = purple
positive = red
negative = blue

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


AA_PROP_DF = pd.read_csv('average_prediction_matrices/aa_properties/aminoacid_properties.csv')
AA_TO_VDW_VOLUME = dict(zip(AA_PROP_DF['abbr'].values, AA_PROP_DF['V22'].values))


def get_antigen_df():

    merged_df_list = []

    for antigen in ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']:
        muts_df = pd.read_csv(f'antigens/{antigen}/mutations.csv')
        info_df = pd.read_csv(f'antigens/{antigen}/structural_info.csv')
        muts_df['resnum'] = muts_df['mutation'].apply(lambda x: int(x[1:-1]))
        merged_df = pd.merge(muts_df, info_df, on=['chain', 'resnum', 'pdb'])
        merged_df_list.append(merged_df)

    antigen_df = pd.concat(merged_df_list)

    # compute structural context from sasa
    antigen_df['is_core'] = antigen_df['sasa'].apply(lambda x: x < 1)
    antigen_df['is_in_between'] = antigen_df['sasa'].apply(lambda x: x >= 1 and x <= 3)
    antigen_df['is_surface'] = antigen_df['sasa'].apply(lambda x: x > 3)

    # compute vdw volume difference
    antigen_df['vdw_mt_minus_vdw_wt'] = antigen_df['mutation'].apply(lambda x: AA_TO_VDW_VOLUME[x[-1]] - AA_TO_VDW_VOLUME[x[0]])

    # only keep absolutely necessary columns
    antigen_df = antigen_df[['mutation', 'sasa', 'is_core', 'is_in_between', 'is_surface', 'vdw_mt_minus_vdw_wt']]

    return antigen_df


def get_megascale_train_dfs():

    muts_df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/mega_thermompnn_neg/train_targets.csv')
    muts_df = muts_df.rename(columns={'variant': 'mutation', 'pdbid': 'pdb', 'chainid': 'chain', 'score': 'ddg'})
    muts_df['resnum'] = muts_df['mutation'].apply(lambda x: int(x[1:-1]))

    info_df = pd.read_csv('megascale_test_set/structural_info.csv')

    megascale_train_df = pd.merge(muts_df, info_df, on=['chain', 'resnum', 'pdb'])

    # compute structural context from sasa
    megascale_train_df['is_core'] = megascale_train_df['sasa'].apply(lambda x: x < 1)
    megascale_train_df['is_in_between'] = megascale_train_df['sasa'].apply(lambda x: x >= 1 and x <= 3)
    megascale_train_df['is_surface'] = megascale_train_df['sasa'].apply(lambda x: x > 3)

    # compute vdw volume difference
    megascale_train_df['vdw_mt_minus_vdw_wt'] = megascale_train_df['mutation'].apply(lambda x: AA_TO_VDW_VOLUME[x[-1]] - AA_TO_VDW_VOLUME[x[0]])

    # only keep absolutely necessary columns
    megascale_train_df = megascale_train_df[['mutation', 'ddg', 'sasa', 'is_core', 'is_in_between', 'is_surface', 'vdw_mt_minus_vdw_wt']]

    # split in stabilizing and destabilizing mutations
    megascale_train_stab_df = megascale_train_df.loc[megascale_train_df['ddg'] <= 0]
    megascale_train_destab_df = megascale_train_df.loc[megascale_train_df['ddg'] > 0]

    return megascale_train_stab_df, megascale_train_destab_df



# antigens get their own hue; the two megascale sets share a hue, split by lightness
ANTIGEN_NAME = 'Antigen stabilizing mutations'
MEGASCALE_STAB_NAME = r'Megascale train ($\Delta \Delta G \leq 0$)'
MEGASCALE_DESTAB_NAME = r'Megascale train ($\Delta \Delta G > 0$)'

DATASET_TO_COLOR = {
    ANTIGEN_NAME: '#D9724A',
    MEGASCALE_STAB_NAME: '#2E5F8A',
    MEGASCALE_DESTAB_NAME: '#8FBBDC',
}


# matplotlib's defaults are 10 for axis labels and ticks
AXIS_LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
LEGEND_FONTSIZE = 10
REGION_LABEL_FONTSIZE = 12
BAR_LABEL_FONTSIZE = 9
PANEL_LETTER_FONTSIZE = 24


def _savefig(savepath):
    '''
    Save the current figure both as a raster (at savepath) and as a vector pdf alongside it.
    '''
    plt.savefig(savepath, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.splitext(savepath)[0] + '.pdf', bbox_inches='tight')


def _clean_axis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, color='0.9', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=TICK_FONTSIZE)


def plot_structural_context_percentages(dfs_by_name, ax=None):
    '''
    Grouped barplot of the percentage of mutations that fall in the core, in-between,
    and surface structural contexts, for each dataframe in dfs_by_name (name -> df).
    '''

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    contexts = ['is_core', 'is_in_between', 'is_surface']
    context_labels = ['Core', 'In between', 'Surface']

    names = list(dfs_by_name.keys())
    x = np.arange(len(contexts))
    width = 0.8 / len(names)

    for i, name in enumerate(names):
        df = dfs_by_name[name]
        percentages = [100 * df[context].sum() / len(df) for context in contexts]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax.bar(x + offset, percentages, width * 0.92, label=f'{name} (N={len(df):,})',
                      color=DATASET_TO_COLOR[name], edgecolor='white', linewidth=0.5)
        ax.bar_label(bars, fmt='%.1f', fontsize=BAR_LABEL_FONTSIZE, padding=2, color='0.25')

    ax.set_xticks(x)
    ax.set_xticklabels(context_labels)
    ax.set_ylabel('Percentage of mutations (%)', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylim(0, 128)  # headroom so the legend clears the tallest bar
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE, loc='upper left')

    _clean_axis(ax)

    return ax


def plot_sasa_distribution(dfs_by_name, ax=None, num_bins=40):
    '''
    Density-normalized histograms of the SASA of the mutated residues, for each dataframe
    in dfs_by_name (name -> df), with the core / in-between / surface cutoffs marked.
    '''

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    # shared bins across datasets, so the shapes are directly comparable
    all_values = np.concatenate([df['sasa'].values for df in dfs_by_name.values()])
    bins = np.linspace(0, np.max(all_values), num_bins + 1)

    max_density = 0.0
    for name, df in dfs_by_name.items():
        values = df['sasa'].values
        color = DATASET_TO_COLOR[name]
        ax.hist(values, bins=bins, density=True, color=color, alpha=0.25)
        densities, _, _ = ax.hist(values, bins=bins, density=True, histtype='step', color=color,
                                  linewidth=1.5, label=f'{name} (N={len(df):,})')
        max_density = max(max_density, np.max(densities))

    # the cutoffs used to define the structural contexts
    for cutoff in [1, 3]:
        ax.axvline(cutoff, color='0.4', linewidth=1.0, linestyle='--', zorder=5)

    ax.set_xlim(0, bins[-1])
    ax.set_ylim(0, max_density * 1.35)  # headroom for the region labels along the top

    # region labels: 'Core' is rotated because the < 1 SASA strip is too narrow to write across,
    # and 'Surface' sits just right of its cutoff line
    ax.text(0.5, 0.98, 'Core', transform=ax.get_xaxis_transform(), ha='center', va='top',
            fontsize=REGION_LABEL_FONTSIZE, color='0.4', rotation=90)
    ax.text(3.3, 0.98, 'Surface', transform=ax.get_xaxis_transform(), ha='left', va='top',
            fontsize=REGION_LABEL_FONTSIZE, color='0.4')

    # sasa is the mean per-atom SASA over the residue's atoms, hence the per-atom units
    ax.set_xlabel(r'SASA (Å$^2$ per atom)', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel('Density', fontsize=AXIS_LABEL_FONTSIZE)
    # raised to just below the 'Surface' label, into the empty right part of the axes
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE, loc='upper right', bbox_to_anchor=(1.0, 0.90))

    _clean_axis(ax)

    return ax


def plot_vdw_volume_difference_distribution(dfs_by_name, ax=None, num_bins=24):
    '''
    Density-normalized histograms of the vdW volume difference (mutant minus wild-type),
    for each dataframe in dfs_by_name (name -> df). Densities rather than counts, since
    the dataframes differ in size by orders of magnitude.
    '''

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    # shared bins across datasets, so the shapes are directly comparable
    all_values = np.concatenate([df['vdw_mt_minus_vdw_wt'].values for df in dfs_by_name.values()])
    bins = np.linspace(np.min(all_values), np.max(all_values), num_bins + 1)

    ax.axvline(0, color='0.75', linewidth=0.8, zorder=0)

    max_density = 0.0
    for name, df in dfs_by_name.items():
        values = df['vdw_mt_minus_vdw_wt'].values
        color = DATASET_TO_COLOR[name]
        ax.hist(values, bins=bins, density=True, color=color, alpha=0.25)
        densities, _, _ = ax.hist(values, bins=bins, density=True, histtype='step', color=color,
                                  linewidth=1.5, label=f'{name} (median={np.median(values):.2f})')
        max_density = max(max_density, np.max(densities))

    ax.set_ylim(0, max_density * 1.45)  # headroom so the legend clears the tallest bin

    ax.set_xlabel(r'vdW volume difference (mutant $-$ wild-type)', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel('Density', fontsize=AXIS_LABEL_FONTSIZE)
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE, loc='upper left')

    _clean_axis(ax)

    return ax


def plot_dataset_mismatch_figure(dfs_by_name, savepath=None):
    '''
    Full figure: SASA distributions next to the vdW volume difference distributions.
    '''

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))

    plot_sasa_distribution(dfs_by_name, ax=axs[0])
    plot_vdw_volume_difference_distribution(dfs_by_name, ax=axs[1])

    plt.tight_layout()

    # publication-style panel letters, placed after tight_layout so they don't shift the axes
    for ax, letter in zip(axs, ['A', 'B']):
        ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=(-42, 2),
                    textcoords='offset points', fontsize=PANEL_LETTER_FONTSIZE,
                    fontweight='bold', va='bottom', ha='left')

    if savepath is not None:
        _savefig(savepath)

    return fig, axs


def _sequential_cmap_from_color(color):
    '''
    White -> color -> a darkened version of color, so every dataset's heatmap keeps the
    hue it has in the other figure while still spanning enough lightness to be readable.
    '''
    rgb = np.array(mpl.colors.to_rgb(color))
    return mpl.colors.LinearSegmentedColormap.from_list('', ['white', rgb, rgb * 0.5])


def _color_aa_ticklabels(ax):
    for ticklabel in ax.get_xticklabels() + ax.get_yticklabels():
        ticklabel.set_color(AA_TO_COLOR[ticklabel.get_text()])


def get_mutation_type_percentage_matrix(df):
    '''
    20x20 matrix of the percentage of rows in df corresponding to each wild-type -> mutant
    pair. Rows are wild-type, columns are mutant, both in ind_to_ol_property order.
    The full matrix sums to 100.
    '''

    matrix = np.zeros((len(ind_to_ol_property), len(ind_to_ol_property)))

    for mutation in df['mutation'].values:
        matrix[ol_to_ind_property[mutation[0]], ol_to_ind_property[mutation[-1]]] += 1

    return 100 * matrix / len(df)


def plot_mutation_type_heatmaps(dfs_by_name, savepath=None):
    '''
    One 20x20 heatmap per dataframe in dfs_by_name (name -> df), in a single row, showing
    the percentage of that dataset's mutations of each wild-type -> mutant type.
    Each panel has its own color scale, since the datasets concentrate very differently.
    '''

    fig, axs = plt.subplots(1, len(dfs_by_name), figsize=(6 * len(dfs_by_name), 6))
    axs = np.atleast_1d(axs)

    ticks = np.arange(len(ind_to_ol_property))

    for ax, (name, df) in zip(axs, dfs_by_name.items()):

        matrix = get_mutation_type_percentage_matrix(df)

        # the diagonal is empty by construction (no wild-type -> wild-type "mutations")
        matrix = np.ma.masked_where(np.eye(len(ind_to_ol_property), dtype=bool), matrix)

        cmap = _sequential_cmap_from_color(DATASET_TO_COLOR[name])
        cmap.set_bad('0.93')

        im = ax.imshow(matrix, cmap=cmap, vmin=0, aspect='equal')

        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(list(ind_to_ol_property), fontsize=TICK_FONTSIZE)
        ax.set_yticklabels(list(ind_to_ol_property), fontsize=TICK_FONTSIZE)
        _color_aa_ticklabels(ax)

        ax.set_xlabel('Mutant', fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel('Wild-type', fontsize=AXIS_LABEL_FONTSIZE)

        # thin white gridlines between cells
        ax.set_xticks(ticks - 0.5, minor=True)
        ax.set_yticks(ticks - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=0.5)
        ax.tick_params(which='minor', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # marginals: mutant (column sums) on top, wild-type (row sums) on the right.
        # bars are colored by amino acid, matching the tick labels
        divider = make_axes_locatable(ax)
        ax_top = divider.append_axes('top', size='20%', pad=0.08, sharex=ax)
        ax_right = divider.append_axes('right', size='20%', pad=0.08, sharey=ax)
        cax = divider.append_axes('right', size='4%', pad=0.55)

        aa_colors = [AA_TO_COLOR[aa] for aa in ind_to_ol_property]
        mt_marginal = matrix.sum(axis=0)
        wt_marginal = matrix.sum(axis=1)

        ax_top.bar(ticks, mt_marginal, width=0.8, color=aa_colors)
        ax_right.barh(ticks, wt_marginal, height=0.8, color=aa_colors)

        for marginal_ax in [ax_top, ax_right]:
            marginal_ax.tick_params(labelsize=TICK_FONTSIZE - 2)
            for spine_name in ['top', 'right']:
                marginal_ax.spines[spine_name].set_visible(False)
        ax_top.tick_params(axis='x', labelbottom=False, length=0)
        ax_right.tick_params(axis='y', labelleft=False, length=0)
        ax_top.set_ylabel('%', fontsize=TICK_FONTSIZE - 2)
        ax_right.set_xlabel('%', fontsize=TICK_FONTSIZE - 2)
        ax_top.set_title(f'{name}\n(N={len(df):,})', fontsize=AXIS_LABEL_FONTSIZE, pad=8)

        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label('Percentage of mutations (%)', fontsize=AXIS_LABEL_FONTSIZE)
        cbar.ax.tick_params(labelsize=TICK_FONTSIZE)
        cbar.outline.set_visible(False)

    plt.tight_layout()

    if savepath is not None:
        _savefig(savepath)

    return fig, axs


if __name__ == '__main__':

    antigen_df = get_antigen_df()

    megascale_train_stab_df, megascale_train_destab_df = get_megascale_train_dfs()

    dfs_by_name = {
        ANTIGEN_NAME: antigen_df,
        MEGASCALE_STAB_NAME: megascale_train_stab_df,
        MEGASCALE_DESTAB_NAME: megascale_train_destab_df,
    }

    plot_dataset_mismatch_figure(dfs_by_name, savepath='dataset_mismatch_figure.png')

    plot_mutation_type_heatmaps(dfs_by_name, savepath='mutation_type_heatmaps.png')

