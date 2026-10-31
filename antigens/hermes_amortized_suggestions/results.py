
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from number_of_atoms_adjustment import get_delta_atoms


IDX_TO_AA = 'GPCAVILMFYWSTNQRHKDE'
AA_TO_IDX = {aa: i for i, aa in enumerate(IDX_TO_AA)}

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


def compute_rosetta_stat(df: pd.DataFrame, agg_stat: str) -> pd.DataFrame:

    agg_stat_to_func = {
        'overall_avg': lambda x: x.mean(),
        'top5_avg': lambda x: x.nsmallest(5).mean(),
        'top10_avg': lambda x: x.nsmallest(10).mean(),
        'top13_avg': lambda x: x.nsmallest(13).mean(),
        'top15_avg': lambda x: x.nsmallest(15).mean(),
        'top20_avg': lambda x: x.nsmallest(20).mean(),
    }
    
    def stats(group):
        reu_scores = group["Rosetta_REU"]
        return pd.Series({
            agg_stat: agg_stat_to_func[agg_stat](reu_scores)
        })
    
    return df.groupby("mutation").apply(stats, include_groups=False).reset_index()


def parse_rosetta_scores(antigen, agg_stat, num_bootstrap_samples, normalize_by_num_heavy_atoms=False, std_mult=0.0, T_abs=None):
    # A per-structure "hit" margin T (in REU) is applied. score = top13avg(WT) -
    # top13avg(mutant), so score > 0 is stabilizing. A mutation counts as a hit only if its
    # effect EXCEEDS the margin T in the intended direction: pre_pos (stabilizing) uses
    # score > T, post_neg (destabilizing) uses score < -T. Larger T is stricter.
    #   - If T_abs is not None, T = T_abs REU (the same absolute margin for every structure).
    #   - Otherwise T = std_mult * std(all raw Rosetta_REU values for that structure).
    # Either way, T=0 reduces exactly to the original score>0 / score<0 criterion.
    # just need to normalize by the wt value
    if antigen == 'rsv_f':
        wt_mut = 'S55S'
        pdbids = ['4jhw', '3rrr']
        num_asym_list = [3, 3]
    elif antigen == 'denv_e':
        wt_mut = 'T55T'
        pdbids = ['1oan', '1ok8']
        num_asym_list = [2, 3]
    else:
        raise ValueError(f'Unknown antigen {antigen}')

    rosetta_scores_dict = {}
    threshold_info = {}

    for key, pdbid, num_asym in zip(['pre_pos', 'post_neg'], pdbids, num_asym_list):

        rosetta_scores_dict[key] = {}
        
        df_raw = pd.read_csv(f'rosetta_analysis/prospective_analysis/{pdbid}_raw_data_50_replicates.csv')

        ## add blosum replicates as well
        df_blosum = pd.read_csv(f'rosetta_analysis/prospective_analysis/blosum_50_replicates_prospective/{pdbid}_raw_data.csv')
        df_blosum = df_blosum[~df_blosum['base_name'].isin(df_raw['base_name'])]
        df_raw = pd.concat([df_raw, df_blosum])

        ## add proteinmpnn replicates as well
        df_mpnn = pd.read_csv(f'rosetta_analysis/proteinmpnn_rosetta/{pdbid}_raw_data_proteinMPNN.csv')
        df_mpnn = df_mpnn[~df_mpnn['base_name'].isin(df_raw['base_name'])]
        df_raw = pd.concat([df_raw, df_mpnn])

        ## remove mutatins without exactly 50 rows (possible pipeline errors, just make sure it's not too many that it skews statistics)
        counts = df_raw.groupby('base_name').size()
        bad = counts[counts != 50]
        if not bad.empty:
            print(f'[{pdbid}] base_name entries without exactly 50 rows:\n{bad.to_string()}')
            # raise ValueError(f'[{pdbid}] base_name entries without exactly 50 rows:\n{bad.to_string()}')
        bad_base_names = bad.index.tolist()
        df_raw = df_raw[~df_raw['base_name'].isin(bad_base_names)]

        ######

        df_raw['mutation'] = df_raw['base_name'].apply(lambda x: x.split('_')[-1])

        # hit margin T (REU): fixed absolute value, or std_mult * std(all raw Rosetta_REU
        # values for this structure, every mutation x every replicate). A mutation must beat
        # the baseline by more than T (pre_pos) or fall short by more than T (post_neg).
        reu_std = float(df_raw['Rosetta_REU'].std())
        if T_abs is not None:
            T = float(T_abs)
            mode = 'abs'
        else:
            T = std_mult * reu_std
            mode = 'std'
        threshold_info[key] = {
            'pdbid': pdbid,
            'mode': mode,
            'std_mult': std_mult,
            'reu_std': reu_std,
            'T': T,
        }

        if normalize_by_num_heavy_atoms:
            # construct mapping from mutation to delta number of heavy atoms
            mut_to_delta_atoms = {mut: get_delta_atoms(mut[0], mut[-1], include_hydrogens=False) for mut in df_raw['mutation'].values}

            with open(f'{antigen}/pdbs/{pdbid}_atom_counts.json', 'r') as f:
                chain_to_num_atoms = json.load(f)
            num_heavy_atoms_wt_all_chains = sum(chain_to_num_atoms[chain_id] for chain_id in chain_to_num_atoms)

        for replicate in tqdm(range(num_bootstrap_samples)):
            # bootstrap sampling of the scores for each mutation
            df_bootstrap = df_raw.groupby('mutation').sample(frac=1.0, replace=True, random_state=replicate)

            # make dataframe averaging out Rosetta_Reu column for each mutation group
            # df_replicate = df_replicate.groupby('mutation').agg({'Rosetta_REU': 'mean'}).reset_index()
            df_bootstrap_stats = compute_rosetta_stat(df_bootstrap, agg_stat)

            if normalize_by_num_heavy_atoms:
                df_bootstrap_stats[agg_stat] = df_bootstrap_stats.apply(lambda row: row[agg_stat] / (num_heavy_atoms_wt_all_chains + (mut_to_delta_atoms[row['mutation']] * num_asym)), axis=1)

            # subtract wt value and flip sign so higher is better
            df_bootstrap_stats['rosetta_delta_reu'] = df_bootstrap_stats.loc[df_bootstrap_stats['mutation'] == wt_mut][agg_stat].values[0] - df_bootstrap_stats[agg_stat]

            if key == 'pre_pos':
                rosetta_scores_dict[key][replicate] = {mut: int(score > T) for mut, score in zip(df_bootstrap_stats['mutation'].values, df_bootstrap_stats['rosetta_delta_reu'].values)}
            elif key == 'post_neg':
                rosetta_scores_dict[key][replicate] = {mut: int(score < -T) for mut, score in zip(df_bootstrap_stats['mutation'].values, df_bootstrap_stats['rosetta_delta_reu'].values)}
            else:
                raise ValueError(f'Invalid key {key}')
        
        df_stats = compute_rosetta_stat(df_raw, agg_stat)
        
        # subtract wt value and flip sign so higher is better
        df_stats['rosetta_delta_reu'] = df_stats.loc[df_stats['mutation'] == wt_mut][agg_stat].values[0] - df_stats[agg_stat]

        if key == 'pre_pos':
            rosetta_scores_dict[key]['all'] = {mut: int(score > T) for mut, score in zip(df_stats['mutation'].values, df_stats['rosetta_delta_reu'].values)}
        elif key == 'post_neg':
            rosetta_scores_dict[key]['all'] = {mut: int(score < -T) for mut, score in zip(df_stats['mutation'].values, df_stats['rosetta_delta_reu'].values)}
        else:
            raise ValueError(f'Invalid key {key}')

    mutations_in_pre_and_post = list(set(list(rosetta_scores_dict['pre_pos']['all'].keys())).intersection(set(list(rosetta_scores_dict['post_neg']['all'].keys()))))
    
    rosetta_scores_dict['pre_pos_post_neg'] = {
        replicate: {
            mut: int(bool(rosetta_scores_dict['pre_pos'][replicate][mut]) and bool(rosetta_scores_dict['post_neg'][replicate][mut]))
            for mut in mutations_in_pre_and_post
        }
        for replicate in range(num_bootstrap_samples)
    }
    rosetta_scores_dict['pre_pos_post_neg']['all'] = {
        mut: int(bool(rosetta_scores_dict['pre_pos']['all'][mut]) and bool(rosetta_scores_dict['post_neg']['all'][mut]))
        for mut in mutations_in_pre_and_post
    }

    return rosetta_scores_dict, threshold_info


def plot_mutation_heatmap(mutations, ax, fontsize):
    num_aas = len(IDX_TO_AA)
    counts = np.zeros((num_aas, num_aas))
    for mut in mutations:
        wt = mut[0]
        mt = mut[-1]
        if wt in AA_TO_IDX and mt in AA_TO_IDX:
            counts[AA_TO_IDX[wt]][AA_TO_IDX[mt]] += 1
    im = ax.imshow(counts, cmap="viridis")
    ax.set_xticks(range(num_aas))
    ax.set_xticklabels(list(IDX_TO_AA), fontsize=fontsize-1)
    ax.set_yticks(range(num_aas))
    ax.set_yticklabels(list(IDX_TO_AA), fontsize=fontsize-1)
    ax.set_xlabel("Mutant", fontsize=fontsize+1)
    ax.set_ylabel("Wildtype", fontsize=fontsize+1)
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize)
    return ax


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib import cm
from matplotlib.legend_handler import HandlerBase


class TextHandler(HandlerBase):
    def __init__(self, text, **kwargs):
        super().__init__(**kwargs)
        self.text = text

    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        from matplotlib.text import Text
        txt = Text(
            x=xdescent + width / 2,
            y=ydescent + height / 2,
            text=self.text,
            fontsize=fontsize + 2,
            ha='center',
            va='center',
            transform=trans,
        )
        return [txt]


def _white_bottom_cmap(name: str, n: int = 256):
    """Return a copy of colormap *name* whose lowest value is pure white."""
    base = plt.get_cmap(name, n)
    colors = base(np.linspace(0, 1, n))
    colors[0] = [1.0, 1.0, 1.0, 1.0]  # force white at the bottom
    return LinearSegmentedColormap.from_list(f"{name}_wb", colors, N=n)
 
 
def split_diagonal_heatmap(
    pos_matrix: np.ndarray,
    neg_matrix: np.ndarray,
    pos_cmap: str = "Blues",
    neg_cmap: str = "Reds",
    pos_norm: Normalize = None,
    neg_norm: Normalize = None,
    title: str = "",
    ax: plt.Axes = None,
    figsize: tuple = (9, 8),
    show_grid: bool = True,
    cell_gap: float = 0.05,
):
    """
    Visualize two same-shaped matrices in a single heatmap.
 
    Each cell is split diagonally:
      - Upper-left  triangle → positive matrix (blue by default)
      - Lower-right triangle → negative matrix (red by default)
 
    Parameters
    ----------
    pos_matrix : 2-D array  Values for positive designs.
    neg_matrix : 2-D array  Values for negative designs (same shape).
    pos_cmap   : Matplotlib colormap name for the positive side.
    neg_cmap   : Matplotlib colormap name for the negative side.
    pos_norm   : Optional shared Normalize instance for the positive side.
                 If None, normalises to [0, max(pos_matrix)].
    neg_norm   : Optional shared Normalize instance for the negative side.
                 If None, normalises to [0, max(neg_matrix)].
    title      : Subplot title.
    ax         : Optional existing Axes to draw into.
    figsize    : Figure size when creating a new figure.
    show_grid  : Draw thin grid lines between cells.
    cell_gap   : Fraction of a cell left as whitespace around each triangle.
 
    Returns
    -------
    fig    : matplotlib Figure
    pos_sm : ScalarMappable for the positive colormap
    neg_sm : ScalarMappable for the negative colormap
    """
    pos = np.asarray(pos_matrix, dtype=float)
    neg = np.asarray(neg_matrix, dtype=float)
 
    if pos.shape != neg.shape:
        raise ValueError("pos_matrix and neg_matrix must have the same shape.")
 
    nrows, ncols = pos.shape
 
    # ── Normalise ────────────────────────────────────────────────────────────
    if pos_norm is None:
        pos_norm = Normalize(vmin=0, vmax=np.nanmax(pos) or 1)
    if neg_norm is None:
        neg_norm = Normalize(vmin=0, vmax=np.nanmax(neg) or 1)
 
    pos_sm = cm.ScalarMappable(norm=pos_norm, cmap=_white_bottom_cmap(pos_cmap))
    neg_sm = cm.ScalarMappable(norm=neg_norm, cmap=_white_bottom_cmap(neg_cmap))
 
    # ── Build triangle patches ───────────────────────────────────────────────
    pos_patches, pos_colors = [], []
    neg_patches, neg_colors = [], []
    g = cell_gap
 
    for row in range(nrows):
        for col in range(ncols):
            x0, x1 = col + g, col + 1 - g
            y0, y1 = (nrows - row - 1) + g, (nrows - row) - g
 
            # Upper-left triangle
            ul = mpatches.Polygon(
                [[x0, y1], [x1, y1], [x0, y0]], closed=True
            )
            pos_patches.append(ul)
            pos_colors.append(pos_sm.to_rgba(pos[row, col]))
 
            # Lower-right triangle
            lr = mpatches.Polygon(
                [[x1, y1], [x1, y0], [x0, y0]], closed=True
            )
            neg_patches.append(lr)
            neg_colors.append(neg_sm.to_rgba(neg[row, col]))
 
    # ── Draw ─────────────────────────────────────────────────────────────────
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
 
    pc_pos = PatchCollection(pos_patches, match_original=False, linewidth=0)
    pc_pos.set_facecolors(pos_colors)
    ax.add_collection(pc_pos)
 
    pc_neg = PatchCollection(neg_patches, match_original=False, linewidth=0)
    pc_neg.set_facecolors(neg_colors)
    ax.add_collection(pc_neg)
 
    if show_grid:
        for i in range(ncols + 1):
            ax.axvline(i, color="lightgrey", linewidth=0.8, zorder=3)
        for j in range(nrows + 1):
            ax.axhline(j, color="lightgrey", linewidth=0.8, zorder=3)
 
    # ── Axes cosmetics ───────────────────────────────────────────────────────
    ax.set_xlim(0, ncols)
    ax.set_ylim(0, nrows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(ncols) + 0.5)
    ax.set_xticklabels(IDX_TO_AA, fontsize=10)
    ax.set_yticks(np.arange(nrows) + 0.5)
    ax.set_yticklabels(list(IDX_TO_AA)[::-1], fontsize=10)
    ax.tick_params(length=0)

    # color the amino-acids on the axes according to their properties
    for aa_i, aa in enumerate(IDX_TO_AA):
        plt.setp(ax.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
    for aa_i, aa in enumerate(IDX_TO_AA):
        plt.setp(ax.get_yticklabels()[len(IDX_TO_AA) - aa_i - 1], color=AA_TO_COLOR[aa])
    
    ax.set_xlabel('Mutant Amino-Acid', fontsize=13)
    ax.set_ylabel('Wild-type Amino-Acid', fontsize=13)

    if title:
        ax.set_title(title, fontsize=17, fontweight="bold", pad=8)
 
    return fig, pos_sm, neg_sm
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# Composite N×2 figure with a configurable chunk split
# ═══════════════════════════════════════════════════════════════════════════════
 
def make_split_heatmap_grid(
    data: list[dict],
    ncols: int = 2,
    chunk_split: int = 1,
    pos_cmap: str = "Blues",
    neg_cmap: str = "Reds",
    pos_label: str = "Positive designs",
    neg_label: str = "Negative designs",
    chunk1_title: str = "Chunk 1",
    chunk2_title: str = "Chunk 2",
    row_labels: list[str] = None,
    figsize: tuple = (12, 16),
    inter_chunk_gap: float = 0.08,
    show_grid: bool = True,
    cell_gap: float = 0.05,
    suptitle_y: float = 1.0,
    extra_col_matrix: np.ndarray = None,
    extra_col_title: str = "BLOSUM62",
    extra_col_cmap: str = "RdBu",
    panel_top_pad: float = 0.55,
    panel_bottom_pad: float = 0.50,
    panel_hspace: float = 0.30,
    panel_wspace: float = 0.25,
) -> plt.Figure:
    """
    Create an (nrows x ncols) figure of split-diagonal heatmaps, divided
    into two vertical chunks, each with its own suptitle.
 
    Parameters
    ----------
    data : list of (nrows * ncols) dicts, each with keys:
        - "pos"   : 2-D array  (positive matrix)
        - "neg"   : 2-D array  (negative matrix)
        - "title" : str         (panel title, optional)
        Panels are laid out in row-major order.
    ncols : number of columns in the grid (default 2).
    chunk_split : row index at which to split the two chunks.
        Rows 0 .. chunk_split-1  → chunk 1  (top).
        Rows chunk_split .. end  → chunk 2  (bottom).
        For example, with 5 rows and chunk_split=1, chunk 1 has 1 row
        and chunk 2 has 4 rows.
    pos_cmap, neg_cmap : colormaps for the two triangle sides.
    pos_label, neg_label : colorbar labels.
    chunk1_title, chunk2_title : suptitles for the two chunks.
    row_labels : list of nrows strings, one per row, displayed vertically
                 to the left of the first column.  None to omit.
    figsize : overall figure size.
    inter_chunk_gap : extra vertical space between the two chunks
                      (fraction of figure height).
    show_grid, cell_gap : forwarded to split_diagonal_heatmap.
    panel_top_pad, panel_bottom_pad : vertical space reserved *in inches* above
        (panel titles) and below (tick labels + xlabel) the axes block of each
        chunk.  The two chunks are given heights that make every panel come out
        exactly the same size, so these must be large enough to fit the text.
    panel_hspace, panel_wspace : spacing between panels within a chunk,
        as a fraction of the panel height / width (same in both chunks).
 
    Returns
    -------
    fig : matplotlib Figure
    """
    n_panels = len(data)
    if n_panels % ncols != 0:
        raise ValueError(
            f"len(data)={n_panels} is not divisible by ncols={ncols}."
        )
    nrows = n_panels // ncols

    if not 1 <= chunk_split < nrows:
        raise ValueError(
            f"chunk_split={chunk_split} must be in [1, {nrows - 1}] "
            f"for a grid with {nrows} rows."
        )

    n_top = chunk_split
    n_bot = nrows - chunk_split

    if row_labels is not None and len(row_labels) != nrows:
        raise ValueError(
            f"Expected {nrows} row_labels, got {len(row_labels)}."
        )

    has_extra = extra_col_matrix is not None
    total_cols = ncols + (1 if has_extra else 0)

    # ── Compute global normalisations ────────────────────────────────────────
    all_pos = np.concatenate([np.asarray(d["pos"]).ravel() for d in data])
    all_neg = np.concatenate([np.asarray(d["neg"]).ravel() for d in data])

    shared_vmax = float(np.nanmax([np.nanmax(all_pos), np.nanmax(all_neg)])) or 1
    pos_norm = Normalize(vmin=0, vmax=shared_vmax)
    neg_norm = Normalize(vmin=0, vmax=shared_vmax)

    # ── Layout via subfigures ────────────────────────────────────────────────
    # Every panel must end up with the *same* axes box, so the two chunks cannot
    # simply get heights proportional to their row counts: each chunk also
    # spends a fixed amount of space on titles / tick labels.  Solve for the
    # common panel height `a` (inches) instead.
    fig = plt.figure(figsize=figsize, constrained_layout=False)

    fig_h = float(figsize[1])
    # `hspace` between two subfigures eats this fraction of the figure height
    # (GridSpec: cell = 1 / (2 + hspace), separation = hspace * cell).
    chunk_gap_in = fig_h * inter_chunk_gap / (2.0 + inter_chunk_gap)
    avail_in = fig_h - chunk_gap_in

    pads_in = panel_top_pad + panel_bottom_pad
    span_top = n_top + (n_top - 1) * panel_hspace   # chunk height in units of `a`
    span_bot = n_bot + (n_bot - 1) * panel_hspace

    panel_h = (avail_in - 2 * pads_in) / (span_top + span_bot)
    if panel_h <= 0:
        raise ValueError(
            f"figsize height {fig_h} is too small for {nrows} rows with "
            f"panel_top_pad={panel_top_pad} and panel_bottom_pad={panel_bottom_pad}."
        )

    h_top = panel_h * span_top + pads_in
    h_bot = panel_h * span_bot + pads_in

    subfigs = fig.subfigures(
        2, 1,
        height_ratios=[h_top, h_bot],
        hspace=inter_chunk_gap,
    )

    sf_top = subfigs[0]
    sf_bot = subfigs[1]

    sf_top.suptitle(chunk1_title, fontsize=18, fontweight="bold", x=0.46, y=suptitle_y)
    sf_bot.suptitle(chunk2_title, fontsize=18, fontweight="bold", x=0.46, y=suptitle_y)

    axes_top = np.atleast_2d(sf_top.subplots(n_top, total_cols))
    axes_bot = np.atleast_2d(sf_bot.subplots(n_bot, total_cols))

    # Flatten into a single list of axes (row-major, total_cols wide)
    all_axes = list(axes_top.ravel()) + list(axes_bot.ravel())

    # Axes for the split-diagonal panels only (first ncols of each row)
    panel_axes = [all_axes[r * total_cols + c] for r in range(nrows) for c in range(ncols)]

    # ── Draw split-diagonal panels ───────────────────────────────────────────
    pos_sm = neg_sm = None
    for ax, d in zip(panel_axes, data):
        _, pos_sm, neg_sm = split_diagonal_heatmap(
            d["pos"],
            d["neg"],
            pos_cmap=pos_cmap,
            neg_cmap=neg_cmap,
            pos_norm=pos_norm,
            neg_norm=neg_norm,
            title=d.get("title", ""),
            ax=ax,
            show_grid=show_grid,
            cell_gap=cell_gap,
        )

    # ── Draw extra BLOSUM column ─────────────────────────────────────────────
    if has_extra:
        bmat = np.asarray(extra_col_matrix, dtype=float)
        babs = np.nanmax(np.abs(bmat[~np.isnan(bmat)])) if np.any(~np.isnan(bmat)) else 1
        blosum_norm = TwoSlopeNorm(vcenter=0, vmin=-babs, vmax=babs)
        blosum_cmap = plt.get_cmap(extra_col_cmap).copy()
        blosum_cmap.set_bad('white')
        blosum_sm = cm.ScalarMappable(norm=blosum_norm, cmap=blosum_cmap)
        blosum_sm.set_array([])

        for r in range(nrows):
            ax_b = all_axes[r * total_cols + ncols]
            ax_b.imshow(bmat, cmap=blosum_cmap, norm=blosum_norm, aspect='equal')
            n_aa = len(IDX_TO_AA)
            ax_b.set_xticks(range(n_aa))
            ax_b.set_xticklabels(list(IDX_TO_AA), fontsize=10)
            ax_b.set_yticks(range(n_aa))
            ax_b.set_yticklabels(list(IDX_TO_AA), fontsize=10)
            ax_b.tick_params(length=0)
            for aa_i, aa in enumerate(IDX_TO_AA):
                plt.setp(ax_b.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
            for aa_i, aa in enumerate(IDX_TO_AA):
                plt.setp(ax_b.get_yticklabels()[n_aa - aa_i - 1], color=AA_TO_COLOR[aa])
            ax_b.set_xlabel('Mutant Amino-Acid', fontsize=11)
            ax_b.set_ylabel('Wild-type Amino-Acid', fontsize=11)
            if extra_col_title:
                ax_b.set_title(extra_col_title, fontsize=17, fontweight="bold", pad=8)

    # ── Row labels on the left-column axes ───────────────────────────────────
    if row_labels is not None:
        for r, label in enumerate(row_labels):
            ax = all_axes[r * total_cols]
            ax.text(
                -0.20, 0.5, label,
                transform=ax.transAxes,
                fontsize=13, fontweight="bold",
                rotation=0, ha="right", va="center",
            )

    # ── Panel positions: identical axes box everywhere ───────────────────────
    left_margin = 0.10 if row_labels else 0.06
    right_margin = 0.78 if has_extra else 0.82
    # The pads are in inches, hence divided by each chunk's own height.
    sf_top.subplots_adjust(
        left=left_margin, right=right_margin,
        bottom=panel_bottom_pad / h_top, top=1.0 - panel_top_pad / h_top,
        hspace=panel_hspace, wspace=panel_wspace,
    )
    sf_bot.subplots_adjust(
        left=left_margin, right=right_margin,
        bottom=panel_bottom_pad / h_bot, top=1.0 - panel_top_pad / h_bot,
        hspace=panel_hspace, wspace=panel_wspace,
    )

    # ── Shared colorbars on the right side of the figure ─────────────────────
    from matplotlib.ticker import MaxNLocator

    # Vertical extent of the panels, in figure coordinates, so the colorbars
    # follow the layout instead of being hard-coded.
    inv = fig.transFigure.inverted()
    panel_bboxes = [inv.transform(ax.bbox.get_points()) for ax in all_axes]
    y_lo = min(float(np.min(p[:, 1])) for p in panel_bboxes)
    y_hi = max(float(np.max(p[:, 1])) for p in panel_bboxes)
    y_span = y_hi - y_lo
    y_mid = 0.5 * (y_lo + y_hi)
    cb_h = 0.30 * y_span
    cb_gap = 0.10 * y_span

    cb_x = right_margin + 0.04
    cb_ax_pos = fig.add_axes([cb_x, y_mid + cb_gap, 0.03, cb_h])
    cb = fig.colorbar(pos_sm, cax=cb_ax_pos, label=pos_label)
    cb.ax.tick_params(labelsize=15)
    cb.set_label(pos_label, fontsize=15)
    cb.locator = MaxNLocator(integer=True)
    cb.update_ticks()

    cb_ax_neg = fig.add_axes([cb_x, y_mid - cb_gap - cb_h, 0.03, cb_h])
    cb = fig.colorbar(neg_sm, cax=cb_ax_neg, label=neg_label)
    cb.ax.tick_params(labelsize=14)
    cb.set_label(neg_label, fontsize=14)
    cb.locator = MaxNLocator(integer=True)
    cb.update_ticks()

    if has_extra:
        cb_ax_blosum = fig.add_axes([cb_x + 0.055, y_mid - 0.25 * y_span, 0.03, 0.5 * y_span])
        cb = fig.colorbar(blosum_sm, cax=cb_ax_blosum)
        cb.ax.tick_params(labelsize=12)
        cb.set_label('BLOSUM62 score', fontsize=12)

    return fig


def make_split_violinplot_grid(
    data: list[tuple],
    ncols: int = 2,
    chunk_split: int = 1,
    chunk1_title: str = "Chunk 1",
    chunk2_title: str = "Chunk 2",
    row_labels: list[str] = None,
    figsize: tuple = (12, 16),
    inter_chunk_gap: float = 0.08,
    suptitle_y: float = 1.0
) -> plt.Figure:
    n_panels = len(data)
    if n_panels % ncols != 0:
        raise ValueError(
            f"len(data)={n_panels} is not divisible by ncols={ncols}."
        )
    nrows = n_panels // ncols
 
    if not 1 <= chunk_split < nrows:
        raise ValueError(
            f"chunk_split={chunk_split} must be in [1, {nrows - 1}] "
            f"for a grid with {nrows} rows."
        )
 
    n_top = chunk_split
    n_bot = nrows - chunk_split
 
    if row_labels is not None and len(row_labels) != nrows:
        raise ValueError(
            f"Expected {nrows} row_labels, got {len(row_labels)}."
        )
 
    fig = plt.figure(figsize=figsize, constrained_layout=False)
 
    subfigs = fig.subfigures(
        2, 1,
        height_ratios=[n_top, n_bot],
        hspace=inter_chunk_gap,
    )
 
    sf_top = subfigs[0]
    sf_bot = subfigs[1]
 
    sf_top.suptitle(chunk1_title, fontsize=18, fontweight="bold", x=0.46, y=suptitle_y)
    sf_bot.suptitle(chunk2_title, fontsize=18, fontweight="bold", x=0.46, y=suptitle_y)
 
    axes_top = np.atleast_2d(sf_top.subplots(n_top, ncols))
    axes_bot = np.atleast_2d(sf_bot.subplots(n_bot, ncols))
 
    all_axes = list(axes_top.ravel()) + list(axes_bot.ravel())
 
    def make_violinplot(ax, d):
        fontsize = 15
        title, blosum_scores_hits, blosum_scores_misses = d

        groups = [(blosum_scores_hits, 'tab:blue'), (blosum_scores_misses, 'tab:red')]
        non_empty = [(scores, pos + 1, c) for pos, (scores, c) in enumerate(groups) if len(scores) > 0]

        if non_empty:
            vp = ax.violinplot([scores for scores, _, _ in non_empty],
                               positions=[pos for _, pos, _ in non_empty],
                               showmeans=True)
            for body, (_, _, c) in zip(vp['bodies'], non_empty):
                body.set_facecolor(c)
                body.set_alpha(0.3)
            for key in ('cmeans', 'cmins', 'cmaxes', 'cbars'):
                vp[key].set_color('dimgray')

        for scores, pos, c in non_empty:
            jitter = np.random.uniform(-0.15, 0.15, size=len(scores))
            ax.scatter(np.full(len(scores), pos) + jitter, scores, color=c, alpha=0.5)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Rosetta Hits', 'Rosetta Misses'], fontsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)
        ax.set_ylabel('BLOSUM62 Score', fontsize=fontsize)
        ax.set_title(title, fontweight="bold", pad=8, fontsize=fontsize+2)
        ax.grid()
        ax.set_box_aspect(1)
 
    for ax, d in zip(all_axes, data):
        make_violinplot(ax, d)
 
    if row_labels is not None:
        for r, label in enumerate(row_labels):
            ax = all_axes[r * ncols]
            ax.text(
                -0.35, 0.5, label,
                transform=ax.transAxes,
                fontsize=13, fontweight="bold",
                rotation=0, ha="right", va="center",
            )
    
    ## set ylim to be the same in all plots
    all_scores = [score for d in data for score in d[1] + d[2]]
    min_score = min(all_scores)
    max_score = max(all_scores)
    for ax in all_axes:
        ax.set_ylim(min_score - 1, max_score + 1)
 
    left_margin = 0.15 if row_labels else 0.08
    sf_top.subplots_adjust(left=left_margin, right=0.95, bottom=0.12, top=0.82,
                           hspace=0.5, wspace=0.4)
    sf_bot.subplots_adjust(left=left_margin, right=0.95, bottom=0.04, top=0.94,
                           hspace=0.5, wspace=0.4)
 
    return fig


def is_mut_in_core(df_struc_info, mut, pre_or_post, antigen):

    if antigen == 'rsv_f':
        if pre_or_post == 'pre':
            pdbid = '4jhw_trimer'
        elif pre_or_post == 'post':
            pdbid = '3rrr'
        else:
            raise ValueError()
    elif antigen == 'denv_e':
        if pre_or_post == 'pre':
            pdbid = '1OAN'
        elif pre_or_post == 'post':
            pdbid = '1ok8'
        else:
            raise ValueError()
    else:
        raise ValueError()
    
    sasa = df_struc_info.loc[df_struc_info['pdb'] == pdbid].loc[df_struc_info['resnum'] == int(mut[1:-1])]['sasa'].values[0]

    return sasa <= 1


def make_combined_fraction_of_hits_plot(
    rosetta_scores_dict, selection_key_to_csvpath, antigen, max_per_site, agg_stat,
    normalize_by_num_heavy_atoms_str, num_bootstrap_samples, out_suffix='', threshold_info=None,
):
    """Generate the combined_fraction_of_hits figure (and standalone legend) for one
    hit threshold. out_suffix is appended to the output filenames; threshold_info (as
    returned by parse_rosetta_scores) is annotated below the plots so it can be cropped
    away. With out_suffix='' and threshold_info=None this reproduces the baseline plot."""

    from scipy.stats import wilcoxon

    fontsize = 17

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    for col, (title, selection_key_hermes, selection_key_proteinmpnn, selection_key_random, selection_key_blosum) in enumerate([
        ('Prefusion Core Stabilizing', 'prefusion_core_stab', 'prefusion_core_stab_proteinmpnn', 'prefusion_core_random', 'prefusion_core_blosum'),
        ('Stab Pre Destab Post', 'stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn', 'pre_post_random', 'pre_post_blosum')
    ]):

        ax = axs[col]

        csvpath_hermes, column_hermes, rosetta_key_hermes = selection_key_to_csvpath[selection_key_hermes]
        csvpath_proteinmpnn, column_proteinmpnn, rosetta_key_proteinmpnn = selection_key_to_csvpath[selection_key_proteinmpnn]
        csvpath_random, column_random, rosetta_key_random = selection_key_to_csvpath[selection_key_random]

        df_hermes = pd.read_csv(csvpath_hermes)
        df_hermes = df_hermes[df_hermes['mutation'].isin(rosetta_scores_dict[rosetta_key_hermes]['all'])].copy()
        df_hermes['rosetta_hit'] = df_hermes['mutation'].map(rosetta_scores_dict[rosetta_key_hermes]['all'])
        if out_suffix == '':
            df_hermes.to_csv(csvpath_hermes.replace('.csv', f'__with_rosetta_{agg_stat}.csv'), index=False)

        df_proteinmpnn = pd.read_csv(csvpath_proteinmpnn)
        df_proteinmpnn = df_proteinmpnn[df_proteinmpnn['mutation'].isin(rosetta_scores_dict[rosetta_key_proteinmpnn]['all'])]

        df_random = pd.read_csv(csvpath_random)
        df_random = df_random[df_random['mutation'].isin(rosetta_scores_dict[rosetta_key_random]['all'])]

        csvpath_blosum, column_blosum, rosetta_key_blosum = selection_key_to_csvpath[selection_key_blosum]
        df_blosum = pd.read_csv(csvpath_blosum)
        df_blosum = df_blosum[df_blosum['mutation'].isin(rosetta_scores_dict[rosetta_key_blosum]['all'])]

        cutoffs = np.sort(df_hermes[column_hermes].unique())
        K = len(cutoffs)

        # =========================
        # HERMES: shape (num_bootstrap_samples, K)
        # =========================
        hermes_curves = np.zeros((num_bootstrap_samples, K))
        hermes_all    = np.zeros(K)
        n_per_cutoff  = np.zeros(K, dtype=int)

        for k, cutoff in enumerate(cutoffs):
            muts_H = df_hermes.loc[df_hermes[column_hermes] >= cutoff, 'mutation'].values
            n_H = len(muts_H)
            n_per_cutoff[k] = n_H
            if n_H == 0:
                continue

            hermes_all[k] = np.mean([
                rosetta_scores_dict[rosetta_key_hermes]['all'][m] for m in muts_H
            ])

            for b in range(num_bootstrap_samples):
                hermes_curves[b, k] = np.mean([
                    rosetta_scores_dict[rosetta_key_hermes][str(b)][m] for m in muts_H
                ])

        hermes_mean = hermes_curves.mean(axis=0)
        hermes_p05  = np.percentile(hermes_curves, 5, axis=0)
        hermes_p95  = np.percentile(hermes_curves, 95, axis=0)



        # =========================
        # RANDOM: shape (num_bootstrap_samples, K)
        # One random draw per bootstrap, size matched to HERMES at each cutoff.
        # =========================
        all_random_muts = df_random['mutation'].values
        random_curves = np.zeros((num_bootstrap_samples, K))

        rng = np.random.default_rng(seed=0)

        for k in range(K):
            n_k = n_per_cutoff[k]
            if n_k == 0:
                continue

            for b in range(num_bootstrap_samples):
                # ## OPTION A (cleanest pairing): one random draw per bootstrap.
                # muts_R = rng.choice(all_random_muts, size=n_k, replace=False)
                # random_curves[b, k] = np.mean([
                #     rosetta_scores_dict[rosetta_key_random][str(b)][m] for m in muts_R
                # ])

                # OPTION B (lower-variance random baseline): average over S draws.
                S = 20
                fracs = []
                for _ in range(S):
                    muts_R = rng.choice(all_random_muts, size=n_k, replace=False)
                    fracs.append(np.mean([
                        rosetta_scores_dict[rosetta_key_random][str(b)][m] for m in muts_R
                    ]))
                random_curves[b, k] = np.mean(fracs)

        random_mean = random_curves.mean(axis=0)
        random_p05  = np.percentile(random_curves, 5, axis=0)
        random_p95  = np.percentile(random_curves, 95, axis=0)


        # =========================
        # BLOSUM TOP-K: shape (num_bootstrap_samples, K)
        # Analogous to HERMES: for each cutoff, take the top n_k blosum
        # mutations sorted by column_blosum descending; bootstrap only the
        # rosetta scores, not the mutation set.
        # =========================
        df_blosum_sorted = df_blosum.sort_values(column_blosum, ascending=False)
        blosum_topk_curves = np.zeros((num_bootstrap_samples, K))
        blosum_topk_all    = np.zeros(K)
        blosum_topk_marginal_scores = np.full(K, np.nan)

        for k in range(K):
            n_k = n_per_cutoff[k]
            if n_k == 0:
                continue

            muts_BK = df_blosum_sorted.head(n_k)['mutation'].values
            blosum_topk_marginal_scores[k] = df_blosum_sorted.iloc[n_k - 1][column_blosum]

            blosum_topk_all[k] = np.mean([
                rosetta_scores_dict[rosetta_key_blosum]['all'][m] for m in muts_BK
            ])

            for b in range(num_bootstrap_samples):
                blosum_topk_curves[b, k] = np.mean([
                    rosetta_scores_dict[rosetta_key_blosum][str(b)][m] for m in muts_BK
                ])

        blosum_topk_mean = blosum_topk_curves.mean(axis=0)
        blosum_topk_p05  = np.percentile(blosum_topk_curves, 5, axis=0)
        blosum_topk_p95  = np.percentile(blosum_topk_curves, 95, axis=0)

        # =========================
        # PROTEINMPNN TOP-K: shape (num_bootstrap_samples, K)
        # Analogous to BLOSUM TOP-K: for each cutoff, take the top n_k
        # ProteinMPNN mutations sorted by column_proteinmpnn descending;
        # bootstrap only the rosetta scores, not the mutation set.
        # =========================
        df_proteinmpnn_sorted = df_proteinmpnn.sort_values(column_proteinmpnn, ascending=False)
        proteinmpnn_topk_curves = np.zeros((num_bootstrap_samples, K))
        proteinmpnn_topk_all    = np.zeros(K)

        for k in range(K):
            n_k = n_per_cutoff[k]
            if n_k == 0:
                continue

            muts_PK = df_proteinmpnn_sorted.head(n_k)['mutation'].values

            proteinmpnn_topk_all[k] = np.mean([
                rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][m] for m in muts_PK
            ])

            for b in range(num_bootstrap_samples):
                proteinmpnn_topk_curves[b, k] = np.mean([
                    rosetta_scores_dict[rosetta_key_proteinmpnn][str(b)][m] for m in muts_PK
                ])

        proteinmpnn_topk_mean = proteinmpnn_topk_curves.mean(axis=0)
        proteinmpnn_topk_p05  = np.percentile(proteinmpnn_topk_curves, 5, axis=0)
        proteinmpnn_topk_p95  = np.percentile(proteinmpnn_topk_curves, 95, axis=0)

        # =========================
        # PAIRED TESTS (pairing on bootstrap index b)
        # =========================
        H_summary  = hermes_curves.mean(axis=1)
        R_summary  = random_curves.mean(axis=1)
        # B_summary  = blosum_curves.mean(axis=1)
        BK_summary  = blosum_topk_curves.mean(axis=1)
        PK_summary  = proteinmpnn_topk_curves.mean(axis=1)

        _, p_value_vs_random           = wilcoxon(H_summary, R_summary,   alternative='greater')
        # _, p_value_vs_blosum           = wilcoxon(H_summary, B_summary,   alternative='greater')
        _, p_value_vs_blosum_topk      = wilcoxon(H_summary, BK_summary,  alternative='greater')
        _, p_value_vs_proteinmpnn_topk = wilcoxon(H_summary, PK_summary,  alternative='greater')

        # Bonferroni correction within panel (3 comparisons per panel)
        p_adj_vs_random           = min(p_value_vs_random * 3, 1.0)
        p_adj_vs_blosum_topk      = min(p_value_vs_blosum_topk * 3, 1.0)
        p_adj_vs_proteinmpnn_topk = min(p_value_vs_proteinmpnn_topk * 3, 1.0)

        med_diff_vs_random           = np.median(H_summary - R_summary)
        # med_diff_vs_blosum           = np.median(H_summary - B_summary)
        med_diff_vs_blosum_topk      = np.median(H_summary - BK_summary)
        med_diff_vs_proteinmpnn_topk = np.median(H_summary - PK_summary)

        # =========================
        # PLOT
        # =========================
        # x-axis: number of mutations at each cutoff. Using the same x for both
        # curves (instead of one ascending and one descending as before) so
        # pointwise comparisons are visually meaningful.
        x_vals = n_per_cutoff

        # sort by x for a clean line plot
        order = np.argsort(x_vals)
        xv = x_vals[order]

        ax.plot(xv, hermes_mean[order], marker='o', color='tab:red', label='HERMES-amortized')
        ax.fill_between(xv, hermes_p05[order], hermes_p95[order],
                        color='tab:red', alpha=0.2) #, label='HERMES top-suggested (bootstrap 5-95%)')
        # ax.plot(xv, hermes_all[order], marker='*', color='red', label='HERMES-amortized (all values)')

        # ax.plot(xv, blosum_mean[order], marker='o', color='tab:green',
        #         label='BLOSUM random (bootstrap mean)')
        # ax.fill_between(xv, blosum_p05[order], blosum_p95[order],
        #                 color='tab:green', alpha=0.2,
        #                 label='BLOSUM random (bootstrap 5-95%)')

        ax.plot(xv, proteinmpnn_topk_mean[order], marker='o', color='tab:gray',
                label='ProteinMPNN')
        ax.fill_between(xv, proteinmpnn_topk_p05[order], proteinmpnn_topk_p95[order],
                        color='tab:gray', alpha=0.2)

        ax.plot(xv, blosum_topk_mean[order], marker='o', color='tab:pink',
                label='BLOSUM62')
        ax.fill_between(xv, blosum_topk_p05[order], blosum_topk_p95[order],
                        color='tab:pink', alpha=0.2) #, label='BLOSUM62 (bootstrap 5-95%)')
        # ax.plot(xv, blosum_topk_all[order], marker='*', color='pink',
        #         label='BLOSUM62 (all values)')

        ax.plot(xv, random_mean[order], marker='o', color='tab:blue', label='Random')
        ax.fill_between(xv, random_p05[order], random_p95[order],
                        color='tab:blue', alpha=0.2) #, label='Random (bootstrap 5-95%)')

        ax.set_ylim(-0.08, 1.1)

        # =========================
        # ANNOTATE
        # =========================
        def sig_hash(p):
            # if p < 1e-3: return '###'
            # elif p < 1e-2: return '##'
            # elif p < 0.05: return '#'
            if p < 0.05: return '#'
            return 'ns'

        def sig_star(p):
            # if p < 1e-3: return '***'
            # elif p < 1e-2: return '**'
            # elif p < 0.05: return '*'
            if p < 0.05: return '*'
            return 'ns'

        def sig_dollar(p):
            # if p < 1e-3: return '$$$'
            # elif p < 1e-2: return '$$'
            # elif p < 0.05: return '$'
            if p < 0.05: return '$'
            return 'ns'

        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold")

        # Significance symbols placed just above the rightmost HERMES point
        x_annot = xv[-1]
        y_right = hermes_mean[order[-1]]
        ax.text(x_annot, y_right + 0.16, sig_dollar(p_adj_vs_proteinmpnn_topk),
                fontsize=fontsize, ha='right', va='bottom', color='black',
                family='monospace')
        ax.text(x_annot, y_right + 0.09, sig_hash(p_adj_vs_blosum_topk),
                fontsize=fontsize, ha='right', va='bottom', color='black',
                family='monospace')
        ax.text(x_annot, y_right + 0.02, sig_star(p_adj_vs_random),
                fontsize=fontsize+2, ha='right', va='bottom', color='black',
                family='monospace')

        if col == 0:
            ax.plot([], [], marker='', linestyle='none',
                    label='p-val < 0.05\nvs. ProteinMPNN',
                    color='tab:orange')
            ax.plot([], [], marker='', linestyle='none',
                    label='p-val < 0.05\nvs. BLOSUM62')
            ax.plot([], [], marker='', linestyle='none',
                    label='p-val < 0.05\nvs. Random')

        ax.set_ylim(0, 1.1)
        ax.set_xlabel('Cumulative top-ranked mutations', fontsize=fontsize+4)
        ax.set_ylabel('Fraction of Rosetta Hits', fontsize=fontsize+4)
        ax.tick_params(axis='both', labelsize=fontsize+2)
        ax.grid(ls='--')

    label_to_sig = {
        'p-val < 0.05\nvs. ProteinMPNN': '$',
        'p-val < 0.05\nvs. BLOSUM62': '#',
        'p-val < 0.05\nvs. Random': '*',
    }

    handles, labels = axs[0].get_legend_handles_labels()
    model_hl = [(h, l) for h, l in zip(handles, labels) if l not in label_to_sig]
    sig_hl   = [(h, l) for h, l in zip(handles, labels) if l in label_to_sig]

    fig.legend(
        [h for h, l in model_hl], [l for h, l in model_hl],
        loc='upper center',
        ncol=4,
        fontsize=fontsize - 2,
        bbox_to_anchor=(0.5, 0.0),
        frameon=True,
        title_fontsize=fontsize - 1,
    )
    sig_handler_map = {label_to_sig[l]: TextHandler(label_to_sig[l]) for h, l in sig_hl}
    fig.legend(
        [label_to_sig[l] for h, l in sig_hl], [l for h, l in sig_hl],
        handler_map=sig_handler_map,
        loc='upper center',
        ncol=3,
        fontsize=fontsize - 2,
        bbox_to_anchor=(0.5, -0.08),
        frameon=True,
        title_fontsize=fontsize - 1,
    )

    plt.tight_layout()
    # threshold annotation placed below the legends so it can be cropped away
    if threshold_info is not None:
        _key_to_name = {'pre_pos': 'Prefusion', 'post_neg': 'Postfusion'}
        _any = next(iter(threshold_info.values()))
        if _any.get('mode') == 'abs':
            _head = f"hit threshold T = {_any['T']:g} REU (absolute)"
        else:
            _head = f"hit threshold T = {_any.get('std_mult', 0):g}*std"
        _parts = []
        for _k in ['pre_pos', 'post_neg']:
            if _k in threshold_info:
                _ti = threshold_info[_k]
                _parts.append(f"{_key_to_name.get(_k, _k)} ({_ti['pdbid']}): "
                              f"std = {_ti['reu_std']:.3f} REU, T = {_ti['T']:.3f} REU")
        _annot = f"{_head}    |    " + "      ".join(_parts)
        fig.text(0.5, -0.18, _annot, ha='center', va='top', fontsize=fontsize - 4)
    plt.savefig(
        f'{antigen}/combined_fraction_of_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}.png',
        bbox_inches='tight'
    )
    plt.savefig(
        f'{antigen}/combined_fraction_of_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}.pdf',
        bbox_inches='tight'
    )
    plt.close()

    all_hl = model_hl + sig_hl



    legend_handles = [h for h, l in model_hl] + [label_to_sig[l] for h, l in sig_hl]
    legend_labels  = [l for h, l in model_hl] + [l for h, l in sig_hl]

    handler_map    = sig_handler_map

    legend_fig, legend_ax = plt.subplots(figsize=(4, len(all_hl) * 0.35 + 0.3))
    legend_ax.axis('off')
    legend_ax.legend(
        legend_handles, legend_labels,
        handler_map=handler_map,
        loc='center',
        ncol=1,
        fontsize=fontsize - 2,
        frameon=True,
    )
    legend_fig.savefig(
        f'{antigen}/combined_fraction_of_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}__legend.png',
        bbox_inches='tight'
    )
    legend_fig.savefig(
        f'{antigen}/combined_fraction_of_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}__legend.pdf',
        bbox_inches='tight'
    )
    plt.close(legend_fig)


def make_suggestions_to_hits_plot(rosetta_scores_dict, selection_key_to_csvpath, antigen, max_per_site,
                                  agg_stat, normalize_by_num_heavy_atoms_str, num_bootstrap_samples,
                                  out_suffix='', threshold_info=None, max_suggestions=80):
    """For each scenario (panel), plot the number of Rosetta hits (x) against the number of model
    suggestions needed to accumulate them (y), as a bootstrap curve with a 5-95% band -- computed
    so as to avoid the survivorship bias of conditioning on 'reached h hits'. Rank a model's
    suggestions best-to-worst by its own score. For resample b, C_b(k) = number of hits among the
    top k suggestions (the cumulative form of the precision-at-k plot). Average over ALL resamples
    at each fixed k to get the mean cumulative curve Cbar(k) and its 5-95 percentile envelope
    (every resample contributes at every k, so there is no conditioning). Then invert: the
    suggestions needed for h hits is Cbar^{-1}(h), and the band is the inverse of the envelope.
    This curve is exactly the inverse of the precision-at-k plot. Random has no score, so
    C_b(k)=k*H_b/N and the inverse is the straight line k = h*N/mean(H_b). Lower is better; y = x
    (dotted) is the best possible. out_suffix is appended to the filenames; threshold_info is
    annotated below the plots so it can be cropped away."""

    fontsize = 17
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    scenarios = [
        ('Prefusion Core Stabilizing', 'prefusion_core_stab', 'prefusion_core_stab_proteinmpnn', 'prefusion_core_random', 'prefusion_core_blosum'),
        ('Stab Pre Destab Post', 'stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn', 'pre_post_random', 'pre_post_blosum'),
    ]

    for col, (title, sk_hermes, sk_proteinmpnn, sk_random, sk_blosum) in enumerate(scenarios):
        ax = axs[col]
        models = [
            ('HERMES-amortized', sk_hermes, 'tab:red'),
            ('ProteinMPNN', sk_proteinmpnn, 'tab:gray'),
            ('BLOSUM62', sk_blosum, 'tab:pink'),
            ('Random', sk_random, 'tab:blue'),
        ]
        max_x = 0
        for label, selection_key, color in models:
            csvpath, column, rosetta_key = selection_key_to_csvpath[selection_key]
            df = pd.read_csv(csvpath)
            df = df[df['mutation'].isin(rosetta_scores_dict[rosetta_key]['all'])].copy()
            if len(df) == 0:
                continue
            keyd = rosetta_scores_dict[rosetta_key]
            B = num_bootstrap_samples

            if column is not None:
                # consider at most max_suggestions, ranked best-to-worst by the model's score
                ordered = df.sort_values(column, ascending=False, kind='mergesort')['mutation'].values[:max_suggestions]
                N = len(ordered)
                # per-replicate cumulative hits among the top-k suggestions, k = 1..N
                A = np.empty((B, N), dtype=int)
                for b in range(B):
                    A[b] = np.fromiter((keyd[str(b)][m] for m in ordered), dtype=int, count=N)
                C = np.cumsum(A, axis=1)
                ks = np.arange(1, N + 1)
                # average / percentiles over ALL replicates at each fixed k (no conditioning)
                Cbar = C.mean(axis=0)
                Clo = np.percentile(C, 5, axis=0)
                Chi = np.percentile(C, 95, axis=0)
                h_max = int(np.floor(Cbar[-1]))
                if h_max < 1:
                    continue
                hs = np.arange(1, h_max + 1)
                # invert: suggestions needed for h hits = Cbar^{-1}(h); band inverts the envelope
                k_mean = np.interp(hs, Cbar, ks)
                k_lo = np.interp(hs, Chi, ks)   # more hits per k -> fewer suggestions
                k_hi = np.interp(hs, Clo, ks)   # fewer hits per k -> more suggestions
                ax.fill_between(hs, k_lo, k_hi, color=color, alpha=0.2)
                ax.plot(hs, k_mean, marker='o', ms=4, color=color, label=label)
                max_x = max(max_x, h_max)
            else:
                # consider at most max_suggestions (random order, so any subset of the pool)
                muts = df['mutation'].values[:max_suggestions]
                N = len(muts)
                # per-resample hit labels; cumulative hits under a random order (one random
                # permutation per resample) give the distribution of C(k) for the random baseline
                labels = np.empty((B, N), dtype=int)
                for b in range(B):
                    labels[b] = np.fromiter((keyd[str(b)][m] for m in muts), dtype=int, count=N)
                Hbar = labels.sum(axis=1).mean()
                if Hbar < 1:
                    continue
                rng = np.random.default_rng(0)
                C = np.empty((B, N), dtype=int)
                for b in range(B):
                    C[b] = np.cumsum(labels[b, rng.permutation(N)])
                ks = np.arange(1, N + 1)
                Cbar = C.mean(axis=0)                # empirical mean cumulative hits at each k
                Chi = np.percentile(C, 95, axis=0)   # more hits per k -> fewer suggestions
                h_max = int(np.floor(Cbar[-1]))
                hs = np.arange(1, h_max + 1)
                # invert the empirical curves (fixed-k mean / percentile, then invert -- the same
                # bias-free construction as the scored models, no conditioning on reaching h hits).
                # Only the lower bound on suggestions-needed is drawn; the upper side would
                # dominate the y-scale.
                k_mean = np.interp(hs, Cbar, ks)
                k_lo = np.interp(hs, Chi, ks)
                ax.plot(hs, k_mean, linestyle='--', color=color, label=f'{label} (mean)')
                ax.plot(hs, k_lo, linestyle='-.', color=color, alpha=0.8, label=f'{label} (lower 5%)')
                max_x = max(max_x, h_max)

        if max_x > 0:
            ax.plot([1, max_x], [1, max_x], linestyle=':', color='black', alpha=0.5, label='ideal (y = x)')

        ax.set_title(title, fontsize=fontsize + 2, fontweight='bold')
        ax.set_xlabel('Number of Rosetta hits', fontsize=fontsize + 4)
        ax.set_ylabel('Suggestions needed', fontsize=fontsize + 4)
        ax.tick_params(axis='both', labelsize=fontsize + 2)
        ax.grid(ls='--')

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, fontsize=fontsize - 3,
               bbox_to_anchor=(0.5, 0.0), frameon=True)

    plt.tight_layout()
    if threshold_info is not None:
        _key_to_name = {'pre_pos': 'Prefusion', 'post_neg': 'Postfusion'}
        _any = next(iter(threshold_info.values()))
        if _any.get('mode') == 'abs':
            _head = f"hit threshold T = {_any['T']:g} REU (absolute)"
        else:
            _head = f"hit threshold T = {_any.get('std_mult', 0):g}*std"
        _parts = []
        for _k in ['pre_pos', 'post_neg']:
            if _k in threshold_info:
                _ti = threshold_info[_k]
                _parts.append(f"{_key_to_name.get(_k, _k)} ({_ti['pdbid']}): "
                              f"std = {_ti['reu_std']:.3f} REU, T = {_ti['T']:.3f} REU")
        _annot = f"{_head}    |    " + "      ".join(_parts)
        fig.text(0.5, -0.18, _annot, ha='center', va='top', fontsize=fontsize - 4)

    plt.savefig(f'{antigen}/suggestions_to_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}.png', bbox_inches='tight')
    plt.savefig(f'{antigen}/suggestions_to_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}.pdf', bbox_inches='tight')
    plt.close()

    # standalone one-column legend (like the precision-at-k plot)
    legend_fig, legend_ax = plt.subplots(figsize=(4, len(handles) * 0.35 + 0.3))
    legend_ax.axis('off')
    legend_ax.legend(handles, labels, loc='center', ncol=1, fontsize=fontsize - 2, frameon=True)
    legend_fig.savefig(f'{antigen}/suggestions_to_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}__legend.png', bbox_inches='tight')
    legend_fig.savefig(f'{antigen}/suggestions_to_hits__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{out_suffix}__legend.pdf', bbox_inches='tight')
    plt.close(legend_fig)


def get_threshold_scores(antigen, agg_stat, normalize_by_num_heavy_atoms, normalize_by_num_heavy_atoms_str,
                         max_per_site, num_bootstrap_samples, spec, overwrite):
    """Compute (or load from cache) the binary rosetta_scores_dict and threshold_info for one
    threshold spec. spec is a dict with 'suffix', 'kind' ('abs' or 'std') and 'value'."""
    suffix = spec['suffix']
    filename = f'{antigen}/rosetta_scores_dict__{num_bootstrap_samples}_samples__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{suffix}.json'
    threshold_filename = f'{antigen}/rosetta_threshold_info__{num_bootstrap_samples}_samples__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}{suffix}.json'
    kwargs = {'T_abs': spec['value']} if spec['kind'] == 'abs' else {'std_mult': spec['value']}

    if not os.path.exists(filename) or overwrite:
        scores, tinfo = parse_rosetta_scores(antigen, agg_stat, num_bootstrap_samples, normalize_by_num_heavy_atoms, **kwargs)
        scores = {key: {str(rep): {mut: int(s) for mut, s in sc.items()} for rep, sc in rd.items()} for key, rd in scores.items()}
        with open(filename, 'w+') as f:
            json.dump(scores, f, indent=4)
        with open(threshold_filename, 'w+') as f:
            json.dump(tinfo, f, indent=4)
    else:
        with open(filename, 'r') as f:
            scores = json.load(f)
        tinfo = None
        if os.path.exists(threshold_filename):
            with open(threshold_filename, 'r') as f:
                tinfo = json.load(f)
    return scores, tinfo


if __name__ == '__main__':

    ## what to plot
    hit_rates_of_all = True
    hits_vs_mutations = True
    suggestions_to_hits = True
    heatmaps_stratified_by_sasa = True
    blosum_scores_distributions = False

    overwrite = False # whether to re-compute the rosetta hits
    NUM_BOOTSTRAP_SAMPLES = 200
    max_per_site = 3

    # Hit-margin thresholds for the hit rates and combined_fraction_of_hits plots.
    # Hit requires score > T (stabilizing) / score < -T (destabilizing), T in REU.
    # 'abs' -> fixed REU value; 'std' -> value * per-structure std of raw Rosetta_REU.
    # The first (suffix '', T=0) is the original criterion and is reused for the heatmaps.
    threshold_specs = [
        {'suffix': '',        'kind': 'abs', 'value': 0.0, 'label': 'T = 0 REU (baseline)'},
        {'suffix': '__T1REU', 'kind': 'abs', 'value': 1.0, 'label': 'T = 1 REU'},
        {'suffix': '__T3REU', 'kind': 'abs', 'value': 3.0, 'label': 'T = 3 REU'},
    ]

    for antigen in ['rsv_f', 'denv_e']:

        print(antigen, flush=True)

        for normalize_by_num_heavy_atoms in [False]: #, True]:

            print('\t', normalize_by_num_heavy_atoms, flush=True)

            if normalize_by_num_heavy_atoms:
                normalize_by_num_heavy_atoms_str = '__normalized_by_num_heavy_atoms'
            else:
                normalize_by_num_heavy_atoms_str = ''

            for agg_stat in ['top13_avg']: # ['overall_avg', 'top20_avg', 'top13_avg']:

                print('\t\t', agg_stat, flush=True)

                selection_key_to_csvpath = {
                    'prefusion_core_stab': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
                    'prefusion_core_stab_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
                    'prefusion_core_random': (f'{antigen}/suggested_mutations__{antigen}__random_prefusion_core__max_per_site_{max_per_site}.csv', None, 'pre_pos'),
                    'prefusion_core_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_prefusion_core.csv', 'blosum_score', 'pre_pos'),
                    'stab_pre_destab_post': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
                    'stab_pre_destab_post_proteinmpnn': (f'{antigen}/suggested_mutations__{antigen}__proteinmpnn_v_48_030__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
                    'pre_post_random': (f'{antigen}/suggested_mutations__{antigen}__random_pre_and_post__max_per_site_{max_per_site}.csv', None, 'pre_pos_post_neg'),
                    'pre_post_blosum': (f'{antigen}/suggested_mutations__{antigen}__blosum62_pre_and_post.csv', 'blosum_score', 'pre_pos_post_neg'),
                }

                filename = f'{antigen}/rosetta_scores_dict__{NUM_BOOTSTRAP_SAMPLES}_samples__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.json'

                if not os.path.exists(filename) or overwrite:
                    rosetta_scores_dict, _ = parse_rosetta_scores(antigen, agg_stat, NUM_BOOTSTRAP_SAMPLES, normalize_by_num_heavy_atoms)
                    rosetta_scores_dict = {key: {str(rep): {mut: int(score) for mut, score in scores.items()} for rep, scores in replicate_dict.items()} for key, replicate_dict in rosetta_scores_dict.items()}
                    with open(filename, 'w+') as f:
                        json.dump(rosetta_scores_dict, f, indent=4)
                else:
                    with open(filename, 'r') as f:
                        rosetta_scores_dict = json.load(f)
                

                if hit_rates_of_all:
                    df_struc_info = pd.read_csv(f'{antigen}/{antigen}_structural_info.csv')

                for spec in threshold_specs:

                    scores_variant, variant_threshold_info = get_threshold_scores(
                        antigen, agg_stat, normalize_by_num_heavy_atoms, normalize_by_num_heavy_atoms_str,
                        max_per_site, NUM_BOOTSTRAP_SAMPLES, spec, overwrite,
                    )
                    out_suffix = spec['suffix']

                    if hit_rates_of_all:
                        print(f"\n===== hit rates ({spec['label']}) =====", flush=True)
                        for selection_key, (csvpath, column, rosetta_key) in selection_key_to_csvpath.items():
                            df = pd.read_csv(csvpath)
                            df = df[df['mutation'].isin(scores_variant[rosetta_key]['all'])]
                            df['pre_core'] = df['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            mutations = df['mutation']
                            mutations_pre_core = df.loc[df['pre_core']]['mutation']
                            ros_hits = sum([scores_variant[rosetta_key]['all'][mut] for mut in mutations])
                            total = len(mutations)
                            ros_hits_pre_core = sum([scores_variant[rosetta_key]['all'][mut] for mut in mutations_pre_core])
                            total_pre_core = len(mutations_pre_core)
                            print(f'{selection_key}:\t{ros_hits} / {total} rosetta hits, {ros_hits_pre_core} / {total_pre_core} rosetta hits in prefusion core')

                    if hits_vs_mutations:
                        make_combined_fraction_of_hits_plot(
                            scores_variant, selection_key_to_csvpath, antigen,
                            max_per_site, agg_stat, normalize_by_num_heavy_atoms_str,
                            NUM_BOOTSTRAP_SAMPLES, out_suffix=out_suffix, threshold_info=variant_threshold_info,
                        )

                    if suggestions_to_hits:
                        make_suggestions_to_hits_plot(
                            scores_variant, selection_key_to_csvpath, antigen,
                            max_per_site, agg_stat, normalize_by_num_heavy_atoms_str,
                            NUM_BOOTSTRAP_SAMPLES, out_suffix=out_suffix, threshold_info=variant_threshold_info,
                        )


                if heatmaps_stratified_by_sasa:
                    ## heatmaps of hits for the "all" entries

                    ## get structural info to identify core vs surface
                    df_struc_info = pd.read_csv(f'{antigen}/{antigen}_structural_info.csv')

                    def make_counts_matrix(mutations):
                        num_aas = len(IDX_TO_AA)
                        counts = np.zeros((num_aas, num_aas))
                        for mut in mutations:
                            wt = mut[0]
                            mt = mut[-1]
                            if wt in AA_TO_IDX and mt in AA_TO_IDX:
                                counts[AA_TO_IDX[wt]][AA_TO_IDX[mt]] += 1
                        return counts

                    data_all = []
                    data_stratified = []
                    row_labels = []
                    sup_titles = []

                    for title, selection_key_hermes, selection_key_proteinmpnn, selection_key_random, selection_key_blosum in [
                        ('Prefusion Core Stabilizing', 'prefusion_core_stab', 'prefusion_core_stab_proteinmpnn', 'prefusion_core_random', 'prefusion_core_blosum'),
                        ('Stab Pre Destab Post', 'stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn', 'pre_post_random', 'pre_post_blosum')
                    ]:
                        sup_titles.append(title)

                        csvpath_hermes, _, rosetta_key_hermes = selection_key_to_csvpath[selection_key_hermes]
                        csvpath_proteinmpnn, _, rosetta_key_proteinmpnn = selection_key_to_csvpath[selection_key_proteinmpnn]
                        csvpath_random, _, rosetta_key_random = selection_key_to_csvpath[selection_key_random]
                        csvpath_blosum, _, rosetta_key_blosum = selection_key_to_csvpath[selection_key_blosum]

                        df_hermes = pd.read_csv(csvpath_hermes)
                        df_hermes = df_hermes[df_hermes['mutation'].isin(rosetta_scores_dict[rosetta_key_hermes]['all'])]
                        df_proteinmpnn = pd.read_csv(csvpath_proteinmpnn)
                        df_proteinmpnn = df_proteinmpnn[df_proteinmpnn['mutation'].isin(rosetta_scores_dict[rosetta_key_proteinmpnn]['all'])]
                        df_random = pd.read_csv(csvpath_random)
                        df_random = df_random[df_random['mutation'].isin(rosetta_scores_dict[rosetta_key_random]['all'])]
                        df_blosum = pd.read_csv(csvpath_blosum)
                        df_blosum = df_blosum[df_blosum['mutation'].isin(rosetta_scores_dict[rosetta_key_blosum]['all'])]

                        if selection_key_hermes == 'prefusion_core_stab':

                            row_labels.append('Pre. Core')

                            hermes_hits = [mut for mut in df_hermes['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 1]
                            hermes_misses = [mut for mut in df_hermes['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 0]

                            data_stratified.append({
                                'pos': make_counts_matrix(hermes_hits),
                                'neg': make_counts_matrix(hermes_misses),
                                'title': f"HERMES"
                            })
                            data_all.append(data_stratified[-1])

                            proteinmpnn_hits = [mut for mut in df_proteinmpnn['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 1]
                            proteinmpnn_misses = [mut for mut in df_proteinmpnn['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 0]

                            data_stratified.append({
                                'pos': make_counts_matrix(proteinmpnn_hits),
                                'neg': make_counts_matrix(proteinmpnn_misses),
                                'title': f"ProteinMPNN"
                            })
                            data_all.append(data_stratified[-1])

                            random_hits = [mut for mut in df_random['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 1]
                            random_misses = [mut for mut in df_random['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 0]

                            data_stratified.append({
                                'pos': make_counts_matrix(random_hits),
                                'neg': make_counts_matrix(random_misses),
                                'title': f"Random"
                            })
                            data_all.append(data_stratified[-1])

                            blosum_hits = [mut for mut in df_blosum['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 1]
                            blosum_misses = [mut for mut in df_blosum['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 0]

                            data_stratified.append({
                                'pos': make_counts_matrix(blosum_hits),
                                'neg': make_counts_matrix(blosum_misses),
                                'title': f"BLOSUM"
                            })
                            data_all.append(data_stratified[-1])

                        elif selection_key_hermes == 'stab_pre_destab_post':

                            ## data_all
                            hermes_hits = [mut for mut in df_hermes['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 1]
                            hermes_misses = [mut for mut in df_hermes['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 0]

                            data_all.append({
                                'pos': make_counts_matrix(hermes_hits),
                                'neg': make_counts_matrix(hermes_misses),
                                'title': f"HERMES"
                            })

                            proteinmpnn_hits = [mut for mut in df_proteinmpnn['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 1]
                            proteinmpnn_misses = [mut for mut in df_proteinmpnn['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 0]

                            data_all.append({
                                'pos': make_counts_matrix(proteinmpnn_hits),
                                'neg': make_counts_matrix(proteinmpnn_misses),
                                'title': f"ProteinMPNN"
                            })

                            random_hits = [mut for mut in df_random['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 1]
                            random_misses = [mut for mut in df_random['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 0]

                            data_all.append({
                                'pos': make_counts_matrix(random_hits),
                                'neg': make_counts_matrix(random_misses),
                                'title': f"Random"
                            })

                            blosum_hits = [mut for mut in df_blosum['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 1]
                            blosum_misses = [mut for mut in df_blosum['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 0]

                            data_all.append({
                                'pos': make_counts_matrix(blosum_hits),
                                'neg': make_counts_matrix(blosum_misses),
                                'title': f"BLOSUM"
                            })

                            ## data_stratified

                            df_hermes['pre_core'] = df_hermes['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_hermes['post_core'] = df_hermes['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_proteinmpnn['pre_core'] = df_proteinmpnn['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_proteinmpnn['post_core'] = df_proteinmpnn['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_random['pre_core'] = df_random['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_random['post_core'] = df_random['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_blosum['pre_core'] = df_blosum['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_blosum['post_core'] = df_blosum['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))

                            ## all combinations of pre_core and post_core
                            for label, pre_core, post_core in [
                                ('Pre. Core\nPost. Core', True, True),
                                ('Pre. Core\nPost. Surface', True, False),
                                ('Pre. Surface\nPost. Core', False, True),
                                ('Pre. Surface\nPost. Surface', False, False),
                            ]:

                                row_labels.append(label)

                                hermes_hits = [mut for mut in df_hermes.loc[(df_hermes['pre_core'] == pre_core) & (df_hermes['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 1]
                                hermes_misses = [mut for mut in df_hermes.loc[(df_hermes['pre_core'] == pre_core) & (df_hermes['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_hermes]['all'][mut] == 0]
                                data_stratified.append({
                                    'pos': make_counts_matrix(hermes_hits),
                                    'neg': make_counts_matrix(hermes_misses),
                                    'title': f"HERMES"
                                })

                                proteinmpnn_hits = [mut for mut in df_proteinmpnn.loc[(df_proteinmpnn['pre_core'] == pre_core) & (df_proteinmpnn['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 1]
                                proteinmpnn_misses = [mut for mut in df_proteinmpnn.loc[(df_proteinmpnn['pre_core'] == pre_core) & (df_proteinmpnn['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_proteinmpnn]['all'][mut] == 0]

                                data_stratified.append({
                                    'pos': make_counts_matrix(proteinmpnn_hits),
                                    'neg': make_counts_matrix(proteinmpnn_misses),
                                    'title': f"ProteinMPNN"
                                })

                                random_hits = [mut for mut in df_random.loc[(df_random['pre_core'] == pre_core) & (df_random['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 1]
                                random_misses = [mut for mut in df_random.loc[(df_random['pre_core'] == pre_core) & (df_random['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_random]['all'][mut] == 0]

                                data_stratified.append({
                                    'pos': make_counts_matrix(random_hits),
                                    'neg': make_counts_matrix(random_misses),
                                    'title': f"Random"
                                })

                                blosum_hits = [mut for mut in df_blosum.loc[(df_blosum['pre_core'] == pre_core) & (df_blosum['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 1]
                                blosum_misses = [mut for mut in df_blosum.loc[(df_blosum['pre_core'] == pre_core) & (df_blosum['post_core'] == post_core)]['mutation'] if rosetta_scores_dict[rosetta_key_blosum]['all'][mut] == 0]

                                data_stratified.append({
                                    'pos': make_counts_matrix(blosum_hits),
                                    'neg': make_counts_matrix(blosum_misses),
                                    'title': f"BLOSUM"
                                })

                        else:
                            raise ValueError()

                    ## build the static BLOSUM62 20x20 matrix (row=WT, col=mutant)
                    blosum62_matrix = np.array(
                        [[BLOSUM62[aa1][aa2] for aa2 in IDX_TO_AA] for aa1 in IDX_TO_AA],
                        dtype=float
                    )
                    np.fill_diagonal(blosum62_matrix, np.nan)

                    ## all together

                    ncols = 4
                    nrows = len(data_all) // ncols

                    fig = make_split_heatmap_grid(
                        data_all,
                        ncols=ncols,
                        chunk_split=1,
                        pos_label = "Rosetta Hits",
                        neg_label = "Rosetta Misses",
                        chunk1_title=sup_titles[0],
                        chunk2_title=sup_titles[1],
                        row_labels=None,
                        figsize=((ncols + 1)*4, nrows*4),
                        inter_chunk_gap = 0.1,
                        show_grid = True,
                        cell_gap = 0.05,
                        suptitle_y = 1.02,
                        extra_col_matrix = blosum62_matrix,
                        extra_col_title = "BLOSUM62",
                        extra_col_cmap = "RdBu",
                    )
                    fig.savefig(f"{antigen}/hits_grids__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.png", dpi=300, bbox_inches="tight")
                    fig.savefig(f"{antigen}/hits_grids__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.pdf", dpi=300, bbox_inches="tight")
                    plt.close()


                    ## only HERMES

                    data_hermes = []
                    for d in data_all:
                        if d['title'] == 'HERMES':
                            data_hermes.append(d)

                    ncols = 1
                    nrows = len(data_hermes) // ncols

                    fig = make_split_heatmap_grid(
                        data_hermes,
                        ncols=ncols,
                        chunk_split=1,
                        pos_label = "Rosetta Hits",
                        neg_label = "Rosetta Misses",
                        chunk1_title=sup_titles[0],
                        chunk2_title=sup_titles[1],
                        row_labels=None,
                        figsize=(ncols*5, nrows*4),
                        inter_chunk_gap = 0.2,
                        show_grid = True,
                        cell_gap = 0.05,
                        suptitle_y = 1.1,
                        # extra_col_matrix = blosum62_matrix,
                        # extra_col_title = "BLOSUM62",
                        # extra_col_cmap = "RdBu",
                    )
                    fig.savefig(f"{antigen}/hits_grids_hermes_only__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.png", dpi=300, bbox_inches="tight")
                    fig.savefig(f"{antigen}/hits_grids_hermes_only__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.pdf", dpi=300, bbox_inches="tight")
                    plt.close()


                    ## stratified

                    ncols = 4
                    nrows = len(data_stratified) // ncols

                    fig = make_split_heatmap_grid(
                        data_stratified,
                        ncols=ncols,
                        chunk_split=1,
                        pos_label = "Rosetta Hits",
                        neg_label = "Rosetta Misses",
                        chunk1_title=sup_titles[0],
                        chunk2_title=sup_titles[1],
                        row_labels=row_labels,
                        figsize=((ncols + 1)*4, nrows*4),
                        inter_chunk_gap = -0.05,
                        show_grid = True,
                        cell_gap = 0.05,
                        suptitle_y = 0.95,
                        extra_col_matrix = blosum62_matrix,
                        extra_col_title = "BLOSUM62",
                        extra_col_cmap = "RdBu",
                    )
                    fig.savefig(f"{antigen}/hits_grids_stratified__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.png", dpi=300, bbox_inches="tight")
                    fig.savefig(f"{antigen}/hits_grids_stratified__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.pdf", dpi=300, bbox_inches="tight")
                    plt.close()


                if blosum_scores_distributions:

                    df_struc_info = pd.read_csv(f'{antigen}/{antigen}_structural_info.csv')

                    def get_blosum_scores_hits_and_misses(mutations, rosetta_key):
                        blosum_scores_hits = []
                        blosum_scores_misses = []
                        for mut in mutations:
                            wt = mut[0]
                            mt = mut[-1]
                            if wt in AA_TO_IDX and mt in AA_TO_IDX:
                                blosum_score = BLOSUM62[wt][mt]
                                if rosetta_scores_dict[rosetta_key]['all'][mut] == 1:
                                    blosum_scores_hits.append(blosum_score)
                                else:
                                    blosum_scores_misses.append(blosum_score)
                        
                        return blosum_scores_hits, blosum_scores_misses
                    
                    data_all = []
                    data_stratified = []
                    row_labels = []
                    sup_titles = []

                    for title, selection_key_hermes, selection_key_proteinmpnn, selection_key_random, selection_key_blosum in [
                        ('Prefusion Core Stabilizing', 'prefusion_core_stab', 'prefusion_core_stab_proteinmpnn', 'prefusion_core_random', 'prefusion_core_blosum'),
                        ('Stab Pre Destab Post', 'stab_pre_destab_post', 'stab_pre_destab_post_proteinmpnn', 'pre_post_random', 'pre_post_blosum')
                    ]:
                        sup_titles.append(title)

                        csvpath_hermes, _, rosetta_key_hermes = selection_key_to_csvpath[selection_key_hermes]
                        csvpath_proteinmpnn, _, rosetta_key_proteinmpnn = selection_key_to_csvpath[selection_key_proteinmpnn]
                        csvpath_random, _, rosetta_key_random = selection_key_to_csvpath[selection_key_random]
                        csvpath_blosum, _, rosetta_key_blosum = selection_key_to_csvpath[selection_key_blosum]

                        df_hermes = pd.read_csv(csvpath_hermes)
                        df_hermes = df_hermes[df_hermes['mutation'].isin(rosetta_scores_dict[rosetta_key_hermes]['all'])]
                        df_proteinmpnn = pd.read_csv(csvpath_proteinmpnn)
                        df_proteinmpnn = df_proteinmpnn[df_proteinmpnn['mutation'].isin(rosetta_scores_dict[rosetta_key_proteinmpnn]['all'])]
                        df_random = pd.read_csv(csvpath_random)
                        df_random = df_random[df_random['mutation'].isin(rosetta_scores_dict[rosetta_key_random]['all'])]
                        df_blosum = pd.read_csv(csvpath_blosum)
                        df_blosum = df_blosum[df_blosum['mutation'].isin(rosetta_scores_dict[rosetta_key_blosum]['all'])]

                        if selection_key_hermes == 'prefusion_core_stab':

                            row_labels.append('Pre. Core')

                            data_stratified.append(("HERMES", *get_blosum_scores_hits_and_misses(df_hermes['mutation'].values, rosetta_key_hermes)))
                            data_all.append(data_stratified[-1])

                            data_stratified.append(("ProteinMPNN", *get_blosum_scores_hits_and_misses(df_proteinmpnn['mutation'].values, rosetta_key_proteinmpnn)))
                            data_all.append(data_stratified[-1])

                            data_stratified.append(("Random", *get_blosum_scores_hits_and_misses(df_random['mutation'].values, rosetta_key_random)))
                            data_all.append(data_stratified[-1])

                            data_stratified.append(("BLOSUM", *get_blosum_scores_hits_and_misses(df_blosum['mutation'].values, rosetta_key_blosum)))
                            data_all.append(data_stratified[-1])

                        elif selection_key_hermes == 'stab_pre_destab_post':

                            ## data_all
                            data_all.append(("HERMES", *get_blosum_scores_hits_and_misses(df_hermes['mutation'].values, rosetta_key_hermes)))
                            data_all.append(("ProteinMPNN", *get_blosum_scores_hits_and_misses(df_proteinmpnn['mutation'].values, rosetta_key_proteinmpnn)))
                            data_all.append(("Random", *get_blosum_scores_hits_and_misses(df_random['mutation'].values, rosetta_key_random)))
                            data_all.append(("BLOSUM", *get_blosum_scores_hits_and_misses(df_blosum['mutation'].values, rosetta_key_blosum)))

                            ## data_stratified

                            df_hermes['pre_core'] = df_hermes['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_hermes['post_core'] = df_hermes['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_proteinmpnn['pre_core'] = df_proteinmpnn['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_proteinmpnn['post_core'] = df_proteinmpnn['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_random['pre_core'] = df_random['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_random['post_core'] = df_random['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))
                            df_blosum['pre_core'] = df_blosum['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'pre', antigen))
                            df_blosum['post_core'] = df_blosum['mutation'].apply(lambda mut: is_mut_in_core(df_struc_info, mut, 'post', antigen))

                            ## all combinations of pre_core and post_core
                            for label, pre_core, post_core in [
                                ('Pre. Core\nPost. Core', True, True),
                                ('Pre. Core\nPost. Surface', True, False),
                                ('Pre. Surface\nPost. Core', False, True),
                                ('Pre. Surface\nPost. Surface', False, False),
                            ]:

                                row_labels.append(label)

                                df_hermes_curr = df_hermes.loc[(df_hermes['pre_core'] == pre_core) & (df_hermes['post_core'] == post_core)]
                                df_proteinmpnn_curr = df_proteinmpnn.loc[(df_proteinmpnn['pre_core'] == pre_core) & (df_proteinmpnn['post_core'] == post_core)]
                                df_random_curr = df_random.loc[(df_random['pre_core'] == pre_core) & (df_random['post_core'] == post_core)]
                                df_blosum_curr = df_blosum.loc[(df_blosum['pre_core'] == pre_core) & (df_blosum['post_core'] == post_core)]

                                data_stratified.append(("HERMES", *get_blosum_scores_hits_and_misses(df_hermes_curr['mutation'].values, rosetta_key_hermes)))
                                data_stratified.append(("ProteinMPNN", *get_blosum_scores_hits_and_misses(df_proteinmpnn_curr['mutation'].values, rosetta_key_proteinmpnn)))
                                data_stratified.append(("Random", *get_blosum_scores_hits_and_misses(df_random_curr['mutation'].values, rosetta_key_random)))
                                data_stratified.append(("BLOSUM", *get_blosum_scores_hits_and_misses(df_blosum_curr['mutation'].values, rosetta_key_blosum)))

                        else:
                            raise ValueError()

                    ## all together

                    ncols = 4
                    nrows = len(data_all) // ncols

                    fig = make_split_violinplot_grid(
                        data_all,
                        ncols=ncols,
                        chunk_split=1,
                        chunk1_title=sup_titles[0],
                        chunk2_title=sup_titles[1],
                        row_labels=None,
                        figsize=(ncols*4, nrows*4),
                        inter_chunk_gap = 0.1,
                        suptitle_y = 1.02,
                    )
                    fig.savefig(f"{antigen}/blosum62_scores__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.png", dpi=300, bbox_inches="tight")
                    fig.savefig(f"{antigen}/blosum62_scores__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.pdf", dpi=300, bbox_inches="tight")
                    plt.close()

                    ## stratified

                    ncols = 4
                    nrows = len(data_stratified) // ncols

                    fig = make_split_violinplot_grid(
                        data_stratified,
                        ncols=ncols,
                        chunk_split=1,
                        chunk1_title=sup_titles[0],
                        chunk2_title=sup_titles[1],
                        row_labels=row_labels,
                        figsize=(ncols*4, nrows*4),
                        inter_chunk_gap = -0.05,
                        suptitle_y = 0.95,
                    )
                    fig.savefig(f"{antigen}/blosum62_scores_stratified__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.png", dpi=300, bbox_inches="tight")
                    fig.savefig(f"{antigen}/blosum62_scores_stratified__{max_per_site}__{agg_stat}{normalize_by_num_heavy_atoms_str}.pdf", dpi=300, bbox_inches="tight")
                    plt.close()

