'''
Overview grids: Spearman correlation between each model matrix and every one of
the 50 amino-acid property-difference matrices, for four (matrix_type, loc)
conditions.

Layout (one file per difference type):
  * one 4 x 50 heatmap per MODEL (4 condition rows x 50 property columns)
  * models stacked vertically, sharing the property x-axis at the bottom
  * property columns ordered/grouped by type (hydrophobic | steric | electronic),
    with separators and type-colored x labels

Two figures:
  property_grid_abs.png     correlations vs |x(j) - x(i)|   (magnitude / symmetric)
  property_grid_signed.png  correlations vs  x(j) - x(i)    (signed / directional)

No Mantel permutation test; no numbers or stars drawn in the cells. destab
matrices are sign-flipped (M -> -M) so higher = less favourable, matching the
earlier analyses. Colormap: positive = blue, negative = red.
'''

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

sys.path.append('..')
from property_importance_analysis import get_model_df #, pretty
from signed_directionality_analysis import signed_property_diff, FLIP_SIGN, OFF, _pearson
from aa_properties.constants import (
    ALL_PROPS, HYDROPHOBIC_PROPS, STERIC_PROPS, ELECTRONIC_PROPS, PROP_TYPE_TO_COLOR,
)

# # 4 conditions on the y-axis of each per-model heatmap (order per the request)
# CONDS = [('mean_pred_stab', 'all'), ('mean_pred_destab', 'all'),
#          ('mean_pred_destab', 'core'), ('mean_pred_destab', 'surface')]
# COND_LABELS = ['stab / all', 'destab / all', 'destab / core', 'destab / surface']

# 4 conditions on the y-axis of each per-model heatmap (order per the request)
CONDS = [('mean_all', 'all'), ('mean_all', 'core'), ('mean_all', 'surface')]
COND_LABELS = ['all', 'core', 'surface']

# properties whose values are negated (x -> -x) before the analysis; flagged as
# '(-) <num>' in the x tick labels. Only affects the signed figure (|x| is invariant).
NEGATED_PROPS = ['V5', 'V6', 'V7', 'V8', 'V16']

# property-type block boundaries (ALL_PROPS = hydrophobic + steric + electronic)
BOUNDS = np.cumsum([0, len(HYDROPHOBIC_PROPS), len(STERIC_PROPS), len(ELECTRONIC_PROPS)])
TYPE_NAMES = ['hydrophobic', 'steric', 'electronic']
PROP_TYPE_OF = ({p: 'hydrophobic' for p in HYDROPHOBIC_PROPS} |
                {p: 'steric' for p in STERIC_PROPS} |
                {p: 'electronic' for p in ELECTRONIC_PROPS})

MODEL_TO_PRETTY_NAME = {
    'blosum62': 'BLOSUM62',
    'neg_ddg': r'$-\Delta \Delta G$ in Megascale',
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
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50'+'\n+ Megascale',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50'+'\n+ Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50'+'\n+ Megascale',
}


def pretty(model):
    '''Display name for a model; falls back to the raw key if not in the map.'''
    return MODEL_TO_PRETTY_NAME.get(model, model)

def available_models():
    sets = [set(os.path.basename(f)[:-4]
                for f in glob.glob(f'./{mt}/{loc}/matrices/*.csv'))
            for (mt, loc) in CONDS]
    avail = set.intersection(*sets)
    order = ['proteinmpnn_v_48_030', 'hermes_py_050',
             'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'neg_ddg',
             'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
             'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']
    exclude = {'proteinmpnn_v_48_002', 'hermes_py_050_ft_cdna117k_relaxed_pred'}
    avail -= exclude
    return [m for m in order if m in avail] + sorted(avail - set(order))


def compute_grids(models, prop_df, use_abs):
    '''model -> (4 x 50) Spearman r array (rows=conditions, cols=ALL_PROPS).'''
    D = {p: signed_property_diff(p, prop_df, use_abs=use_abs)[OFF] for p in ALL_PROPS}
    D_rank_full = {p: None for p in ALL_PROPS}   # ranks depend on mask, compute per model
    grids = {}
    for model in models:
        A = np.full((len(CONDS), len(ALL_PROPS)), np.nan)
        for ci, (mt, loc) in enumerate(CONDS):
            M = get_model_df(model, mt, loc).values.astype(float)
            if FLIP_SIGN[mt]:
                M = -M
            m = M[OFF]
            mask = np.isfinite(m)
            m_rank = rankdata(m[mask])
            for pi, p in enumerate(ALL_PROPS):
                A[ci, pi] = _pearson(m_rank, rankdata(D[p][mask]))
        grids[model] = A
    return grids


def plot_grid(models, grids, use_abs, out_dir='.'):
    vmax = max(np.nanmax(np.abs(grids[m])) for m in models)
    n = len(models)

    ## NaN cells (e.g. properties with no variation) are drawn in light grey
    cmap = plt.get_cmap('RdBu').with_extremes(bad='lightgray')

    plt.rcParams.update({'font.size': 13})
    fig, axes = plt.subplots(n, 1, sharex=True,
                             figsize=(12.5, 0.62 * n + 2.6))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.235, right=0.90, top=0.92, bottom=0.16, hspace=0.16)

    for ax, model in zip(axes, models):
        im = ax.imshow(grids[model], cmap=cmap, vmin=-vmax, vmax=vmax,
                       aspect='auto')
        ax.set_yticks([])                       # condition y-labels removed (added manually)
        ax.set_ylabel(pretty(model), rotation=0, ha='right', va='center',
                      fontsize=13, labelpad=12)
        ax.tick_params(length=0)
        for b in BOUNDS[1:-1]:
            ax.axvline(b - 0.5, color='black', linewidth=1.4)
        # thin white grid between condition rows
        ax.set_yticks(np.arange(-.5, len(CONDS), 1), minor=True)
        ax.grid(which='minor', axis='y', color='white', linewidth=1.0)

    # x tick labels (all 50 properties), colored by type, on the bottom axis
    axb = axes[-1]
    axb.set_xticks(range(len(ALL_PROPS)))
    axb.set_xticklabels([(r'($-$) ' if p in NEGATED_PROPS else '') + p.lstrip('V')
                         for p in ALL_PROPS], rotation=90, fontsize=12)
    for tick, p in zip(axb.get_xticklabels(), ALL_PROPS):
        tick.set_color(PROP_TYPE_TO_COLOR[PROP_TYPE_OF[p]])

    # property-type group labels just below the x-tick labels, centered on each block
    trans = axb.get_xaxis_transform()           # x = data, y = axes fraction
    for k, tname in enumerate(TYPE_NAMES):
        xc = (BOUNDS[k] + BOUNDS[k + 1] - 1) / 2
        axb.text(xc, -0.75, tname, transform=trans, ha='center', va='top',
                 fontsize=15, fontweight='bold',
                 color=PROP_TYPE_TO_COLOR[tname], clip_on=False)

    cax = fig.add_axes([0.915, 0.16, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Spearman r with %s' % (r"$|D^{prop}|$" if use_abs else r"$D^{prop}$"), fontsize=17)
    cb.ax.tick_params(labelsize=15)

    kind = ('magnitude  |x(j) - x(i)|' if use_abs else 'signed  x(j) - x(i)')
    fig.suptitle(f'Model matrix vs property difference ({kind})   '
                 '— destab sign-flipped', fontsize=14, y=0.985)

    stem = os.path.join(out_dir, f'property_grid_mean_all_{"abs" if use_abs else "signed"}')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure to {stem}.png and {stem}.pdf')


if __name__ == '__main__':
    prop_df = pd.read_csv('../aa_properties/aminoacid_properties.csv', index_col='abbr')
    prop_df[NEGATED_PROPS] = -prop_df[NEGATED_PROPS]
    print('Negated properties:', ', '.join(NEGATED_PROPS))
    models = available_models()
    print(f'{len(models)} models:', ', '.join(models))
    for use_abs in (True, False):
        grids = compute_grids(models, prop_df, use_abs=use_abs)
        plot_grid(models, grids, use_abs=use_abs)
