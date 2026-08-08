
import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib.pyplot as plt

import sys
sys.path.append('..')
from aa_properties.constants import HYDROPHOBIC_PROPS, STERIC_PROPS, ELECTRONIC_PROPS, PROP_TYPE_TO_PROPS, PROP_TYPES, ALL_PROPS, PROP_TYPE_TO_COLOR


def get_property_difference_distribution(muts, df_prop, prop, method='directional'):
    '''
    For each mutation `mut` (e.g. "W1Q": wt residue, position, mt residue),
    compute prop(mt) - prop(wt) for the given property.
    '''

    # map single-letter amino acid code -> property value (fast, vectorized lookup)
    aa_to_prop = dict(zip(df_prop['abbr'], df_prop[prop]))

    muts = pd.Series(muts, dtype=object)
    aa_wt = muts.str[0]
    aa_mt = muts.str[-1]
    if method == 'directional':
        diff = aa_mt.map(aa_to_prop) - aa_wt.map(aa_to_prop)
    elif method == 'absolute':
        diff = abs(aa_mt.map(aa_to_prop) - aa_wt.map(aa_to_prop))
    else:
        raise ValueError
    
    return diff.dropna().values


# property -> its type ('hydrophobic' / 'steric' / 'electronic'), for coloring
PROP_TO_TYPE = {}
for _ptype, _props in PROP_TYPE_TO_PROPS.items():
    for _p in _props:
        PROP_TO_TYPE[_p] = _ptype


def model_to_info(model):

    df_struc_info = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/test_targets_with_struct_annotation.csv')

    if model == 'neg_ddg':
        df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/test_targets_with_struct_annotation.csv', low_memory=False)
        pred_col = 'score'
        df[pred_col] = -df[pred_col] # negate ddg so that higher means more stable
        cutoffs = [-1, 1]
    elif model == 'hermes_py_050':
        df = pd.read_csv(f'/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/results/{model}/test_targets-{model}-use_mt_structure=0.csv')
        df = pd.merge(df, df_struc_info, on='name,score,pdbid,chainid,position,variant,score'.split(','))
        pred_col = 'log_proba_mt__minus__log_proba_wt'
        cutoffs = [-4, 0.5]
    
    return df, pred_col, cutoffs


if __name__ == '__main__':


    for model in ['hermes_py_050', 'neg_ddg']:

        for method in ['absolute', 'directional']:

            df, pred_col, cutoffs = model_to_info(model)

            # all figures for this model go into a dedicated directory
            outdir = model + '_' + method
            os.makedirs(outdir, exist_ok=True)

            df_prop = pd.read_csv('../aa_properties/aminoacid_properties.csv')

            # ---------------------------------------------------------------------
            # Compute property-difference distributions stratified two ways:
            #   - location: all sites / surface (sasa > 3) / core (sasa < 1)
            #   - predicted stability: all (null) / destab / neutral / stab
            # distributions[loc][cat][prop] -> 1D array of property differences.
            # ---------------------------------------------------------------------
            LOCATIONS = ['all_sites', 'surface', 'core']
            location_masks = {
                'all_sites': np.ones(len(df), dtype=bool),
                'surface': (df['sasa'].values > 3),
                'core': (df['sasa'].values < 1),
            }

            distributions = {loc: {'all': {}, 'neutral': {}, 'stab': {}, 'destab': {}} for loc in LOCATIONS}

            for loc in LOCATIONS:
                df_loc = df.loc[location_masks[loc]]
                for prop in ALL_PROPS:

                    # all (null for this location stratum)
                    distributions[loc]['all'][prop] = get_property_difference_distribution(df_loc['variant'].values, df_prop, prop, method)

                    # destab
                    destab_df = df_loc.loc[df_loc[pred_col] < cutoffs[0]]
                    distributions[loc]['destab'][prop] = get_property_difference_distribution(destab_df['variant'].values, df_prop, prop, method)

                    # neutral
                    neutral_df = df_loc.loc[np.logical_and(df_loc[pred_col] >= cutoffs[0], df_loc[pred_col] <= cutoffs[1])]
                    distributions[loc]['neutral'][prop] = get_property_difference_distribution(neutral_df['variant'].values, df_prop, prop, method)

                    # stab
                    stab_df = df_loc.loc[df_loc[pred_col] > cutoffs[1]]
                    distributions[loc]['stab'][prop] = get_property_difference_distribution(stab_df['variant'].values, df_prop, prop, method)


            # ---------------------------------------------------------------------
            # Figure: per location, the three predicted-stability categories
            # (destab / neutral / stab) drawn AGAINST EACH OTHER as grouped violins.
            # For every property in ALL_PROPS there are three offset violins:
            #   - destab = red, neutral = gray, stab = blue.
            #
            # Each property is standardized by the mean/std of its pooled distribution
            # (key "all" = destab+neutral+stab), so the properties share a common scale
            # across the 50 properties. Within each property the three violins share a
            # single density scaling so their widths are directly comparable.
            # ---------------------------------------------------------------------

            from scipy.stats import gaussian_kde

            categories = ['destab', 'neutral', 'stab']
            CAT_COLORS = {'destab': 'red', 'neutral': 'gray', 'stab': 'blue'}
            CAT_OFFSETS = {'destab': -0.27, 'neutral': 0.0, 'stab': 0.27}
            MAX_HW = 0.12   # max half-width of each violin (3 per property)

            # large fonts so the figure is legible
            FS_TITLE = 30
            FS_LABEL = 26
            FS_TICK = 20
            FS_LEGEND = 22

            def category_violin(ax, data, center, color, scale):
                '''Draw a symmetric violin (KDE) centered on the vertical line x=center.'''
                kde = gaussian_kde(data)
                ys = np.linspace(data.min(), data.max(), 200)
                dens = kde(ys) * scale
                ax.fill_betweenx(ys, center - dens, center + dens, facecolor=color,
                                edgecolor='black', linewidth=0.6, alpha=0.8)

                # mean marker: horizontal tick across the violin
                mu = float(np.mean(data))
                w = float(kde(mu)[0]) * scale
                ax.plot([center - w, center + w], [mu, mu], color='black', linewidth=1.4, zorder=3)

            n_props = len(ALL_PROPS)
            from matplotlib.patches import Patch
            from matplotlib.lines import Line2D

            def std_by_pooled(loc, cat, prop):
                '''Standardize a category's property diffs by the pooled (all) mean/std.'''
                pooled = np.asarray(distributions[loc]['all'][prop], dtype=float)
                mu = np.mean(pooled)
                sd = np.std(pooled)
                if sd == 0 or not np.isfinite(sd):
                    sd = 1.0
                vals = np.asarray(distributions[loc][cat][prop], dtype=float)
                return (vals - mu) / sd

            def make_category_violin_figure(out_path):
                '''
                Grouped-violin figure: one panel per location, each drawing the three
                categories (destab/neutral/stab) against each other per property.
                '''
                fig, axes = plt.subplots(
                    nrows=len(LOCATIONS), ncols=1,
                    figsize=(max(28, 0.7 * n_props), 18),
                    sharex=True,
                )
                if len(LOCATIONS) == 1:
                    axes = [axes]

                for ax, loc in zip(axes, LOCATIONS):
                    for i, prop in enumerate(ALL_PROPS):
                        cat_std = {cat: std_by_pooled(loc, cat, prop) for cat in categories}

                        # shared density scale so the three violins are width-comparable
                        peak = 0.0
                        for d in cat_std.values():
                            if len(d) > 1 and np.std(d) > 0:
                                peak = max(peak, gaussian_kde(d)(np.linspace(d.min(), d.max(), 200)).max())
                        scale = MAX_HW / peak if peak > 0 else 0.0

                        for cat in categories:
                            d = cat_std[cat]
                            if len(d) > 1 and np.std(d) > 0:
                                center = i + CAT_OFFSETS[cat]
                                ax.plot([center, center], [d.min(), d.max()], color='black', linewidth=0.6, zorder=1)
                                category_violin(ax, d, center, CAT_COLORS[cat], scale)

                    ax.axhline(0.0, color='gray', linewidth=1.0, linestyle='--', alpha=0.6, zorder=0)
                    ax.set_title(loc, fontsize=FS_TITLE, fontweight='bold')
                    ax.set_ylabel('standardized\nproperty diff', fontsize=FS_LABEL)
                    ax.tick_params(axis='y', labelsize=FS_TICK)
                    ax.margins(y=0.12)

                # x ticks = properties
                axes[-1].set_xticks(np.arange(n_props))
                axes[-1].set_xticklabels(ALL_PROPS, rotation=90, fontsize=FS_TICK)
                axes[-1].set_xlim(-1, n_props)

                # legend: one entry per category
                legend_handles = [Patch(facecolor=CAT_COLORS[cat], edgecolor='black', alpha=0.8, label=cat)
                                for cat in categories]
                axes[0].legend(handles=legend_handles, fontsize=FS_LEGEND, ncol=1,
                            loc='upper left', bbox_to_anchor=(1.01, 1.0),
                            borderaxespad=0.0)

                fig.tight_layout()
                fig.savefig(out_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f'saved figure to {os.path.abspath(out_path)}')

            make_category_violin_figure(
                os.path.join(outdir, 'property_distributions_by_category.png'),
            )

            # ---------------------------------------------------------------------
            # Scatter: per location, the mean standardized property difference of each
            # category (destab/neutral/stab), per property, plotted against each other.
            # Dot color encodes category (destab=red, neutral=gray, stab=blue); a small
            # x-jitter keeps the three dots per property from overlapping.
            # ---------------------------------------------------------------------

            CAT_DOT_OFFSETS = {'destab': -0.2, 'neutral': 0.0, 'stab': 0.2}
            MARKER_SIZE = 90

            def cat_mean(loc, cat, prop):
                '''Mean standardized (by pooled) property diff for this category; nan if empty.'''
                d = std_by_pooled(loc, cat, prop)
                if len(d) < 1:
                    return np.nan
                return float(np.mean(d))

            def make_category_mean_scatter(out_path):
                fig, axes = plt.subplots(
                    nrows=len(LOCATIONS), ncols=1,
                    figsize=(max(28, 0.7 * n_props), 18),
                    sharex=True, sharey=True,
                )
                if len(LOCATIONS) == 1:
                    axes = [axes]

                for ax, loc in zip(axes, LOCATIONS):
                    for cat in categories:
                        xs, ys = [], []
                        for i, prop in enumerate(ALL_PROPS):
                            ys.append(cat_mean(loc, cat, prop))
                            xs.append(i + CAT_DOT_OFFSETS[cat])
                        ax.scatter(xs, ys, c=CAT_COLORS[cat], marker='o', s=MARKER_SIZE,
                                edgecolors='black', linewidths=0.6, alpha=0.9, zorder=3)

                    ax.axhline(0.0, color='gray', linewidth=1.0, linestyle='--', alpha=0.6, zorder=0)
                    ax.set_title(loc, fontsize=FS_TITLE, fontweight='bold')
                    ax.set_ylabel('mean standardized\nproperty diff', fontsize=FS_LABEL)
                    ax.tick_params(axis='y', labelsize=FS_TICK)
                    ax.grid(axis='x', color='gray', alpha=0.2, linewidth=0.5)
                    ax.margins(y=0.05)

                axes[-1].set_xticks(np.arange(n_props))
                axes[-1].set_xticklabels(ALL_PROPS, rotation=90, fontsize=FS_TICK)
                axes[-1].set_xlim(-1, n_props)

                legend_handles = [
                    Line2D([0], [0], marker='o', color='black', linestyle='None',
                        markersize=14, markerfacecolor=CAT_COLORS[cat], label=cat)
                    for cat in categories
                ]
                axes[0].legend(handles=legend_handles, fontsize=FS_LEGEND, ncol=1,
                            loc='upper left', bbox_to_anchor=(1.01, 1.0),
                            borderaxespad=0.0)

                fig.tight_layout()
                fig.savefig(out_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f'saved figure to {os.path.abspath(out_path)}')

            make_category_mean_scatter(
                os.path.join(outdir, 'property_category_means.png'),
            )

