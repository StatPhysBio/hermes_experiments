
import os
import numpy as np
import pandas as pd

from typing import Union

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

# BASE_MODELS = ['rosetta', 'proteinmpnn_v_48_030', 'thermompnn', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_cdna117k_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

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


import matplotlib.pyplot as plt
import matplotlib.cm as cm

color_list = cm.get_cmap('tab20').colors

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
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,
    'rosetta': orange,
    'blosum62': pink,
}

MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN (+ Megascale)',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',
    'hermes_py_050': 'HERMES'+r'-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES'+r'-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+' + cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+' + Megascale',
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50 Untr.'+'\n+ Megascale',
    'rosetta': 'Rosetta',
    'blosum62': 'BLOSUM62',
}


def filter_only_positive(df, antigen):
    df_base = pd.read_csv(f'./{antigen}/mutations.csv')
    df_base = df_base.loc[:, ['mutation', 'type']]
    if "type" in df.columns:
        df = df.drop(columns=["type"], inplace=False)
    df = df.merge(df_base, on=['mutation'])
    return df.loc[df["type"] == "positive"]

def exclude_blosum62(models):
    return [model for model in models if model != 'blosum62']

def get_successes(model_idx: Union[str, int]):

    row_filter_fn = lambda antigen, label: True
    mutation_filter_fn = lambda antigen, label, mutation: True

    if model_idx == 'ensemble':
        model_idx_str = ''
        models = ['blosum62', 'rosetta', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']
    else: # an int between 0 and 9 inclusive
        model_idx_str = f'-model_idx={model_idx}'
        models = ['hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

    # --------------------------------------------------------
    # Build final_df_dict
    # --------------------------------------------------------
    final_df_dict = {}
    for model in models:
        final_df_dict[model] = []

    for antigen_name in ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']:

        results_dir = f'./{antigen_name}/results'

        dfs = {}
        for model in exclude_blosum62(models):
            dfs[model] = filter_only_positive(pd.read_csv(os.path.join(results_dir, f'{model}{model_idx_str}.csv')), antigen_name)

        # Apply row filter by (antigen, label) and by (antigen, label, mutation)
        for model in exclude_blosum62(models):
            mask = dfs[model]['label'].apply(lambda lbl: row_filter_fn(antigen_name, lbl))
            mask = mask & dfs[model].apply(
                lambda r: mutation_filter_fn(antigen_name, r['label'], r['mutation']), axis=1)
            dfs[model] = dfs[model][mask].reset_index(drop=True)

        # Skip antigen entirely if no rows remain after filtering
        if len(dfs[exclude_blosum62(models)[0]]) == 0:
            continue

        # Sort rows: first by residue number, then by label
        for model in exclude_blosum62(models):
            dfs[model]['resnum'] = dfs[model]['mutation'].apply(lambda mut: int(mut[1:-1]))
            dfs[model] = dfs[model].sort_values(by=['resnum'], ascending=[True]).reset_index(drop=True)
            dfs[model] = dfs[model].drop('resnum', axis=1)
            dfs[model] = dfs[model].sort_values(by=['label'], ascending=[True]).reset_index(drop=True)

        for i, model in enumerate(models):

            if model == 'blosum62':
                df = dfs[exclude_blosum62(models)[0]] # dummy
                b62_scores = [BLOSUM62[mut[0]][aa] for mut in df['mutation'].tolist() for aa in AMINOACIDS]
                b62_scores_matrix = np.array(b62_scores).reshape(len(df), len(AMINOACIDS))
                sorted_indices = np.argsort(b62_scores_matrix, axis=1)[:, ::-1]
                ranks = np.empty_like(sorted_indices)
                ranks[np.arange(len(df))[:, None], sorted_indices] = np.arange(len(AMINOACIDS)) + 1
                rank_mt_list = []
                for mut in df['mutation'].tolist():
                    mt_aa = mut[-1]
                    rank_mt = ranks[len(rank_mt_list), np.where(np.array(list(AMINOACIDS)) == mt_aa)[0][0]]
                    rank_mt_list.append(rank_mt)

                final_df_dict[model].extend(rank_mt_list)
            else:
                final_df_dict[model].extend([str(row["rank_wt"]) + r' $\rightarrow$ ' + str(row["rank_mt"]) for _, row in dfs[model].iterrows()])

    # --------------------------------------------------------
    # Summary rows
    # --------------------------------------------------------
    num_mutations = len(final_df_dict[models[0]])

    strong, moderate, weak = [], [], []
    for model in models:

        if model == 'blosum62':
            mt_ranks = [int(x) for x in final_df_dict[model]]
            num_strong = sum(1 for rank in mt_ranks if rank <= 3)
            num_moderate = sum(1 for rank in mt_ranks if rank <= 6)
            num_weak = num_moderate  # dummy
        else:
            ranks_list = final_df_dict[model]
            num_strong, num_moderate, num_weak = 0, 0, 0
            for ranks in ranks_list:
                mt_rank = int(ranks.split(r' $\rightarrow$ ')[1])
                wt_rank = int(ranks.split(r' $\rightarrow$ ')[0])

                if mt_rank < wt_rank:
                    num_weak += 1
                    if mt_rank <= 6:
                        num_moderate += 1
                    if mt_rank <= 3:
                        num_strong += 1

        strong.append(num_strong)
        moderate.append(num_moderate)
        weak.append(num_weak)

    return models, strong, moderate, weak


if __name__ == '__main__':

    model_to_results = {}

    for model_idx in ['ensemble', 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:

        for model, s, m, w in zip(*get_successes(model_idx)):

            if model not in model_to_results:

                model_to_results[model] = {
                    'ensemble': {},
                    'individual_models': {'strong': [], 'moderate': [], 'weak': []}
                }

            if model_idx == 'ensemble':
                model_to_results[model]['ensemble']['strong'] = s
                model_to_results[model]['ensemble']['moderate'] = m
                model_to_results[model]['ensemble']['weak'] = w
            else:
                model_to_results[model]['individual_models']['strong'].append(s)
                model_to_results[model]['individual_models']['moderate'].append(m)
                model_to_results[model]['individual_models']['weak'].append(w)


    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # Global font size: controls title, axis labels, ticks, and legends.
    FONTSIZE = 15
    plt.rcParams.update({
        'font.size': FONTSIZE,
        'axes.titlesize': FONTSIZE+2,
        'axes.labelsize': FONTSIZE+2,
        'xtick.labelsize': FONTSIZE,
        'ytick.labelsize': FONTSIZE,
        'legend.fontsize': FONTSIZE,
        'legend.title_fontsize': FONTSIZE,
    })

    categories = ['weak', 'moderate', 'strong']
    cat_offsets = {'weak': -0.26, 'moderate': 0.0, 'strong': 0.26}
    cat_alpha = {'weak': 0.4, 'moderate': 0.65, 'strong': 1.0}
    # ensemble points: distinguish the three strength levels by marker shape (not by fade)
    cat_marker = {'weak': 'o', 'moderate': 'D', 'strong': '*'}
    cat_marker_size = {'weak': 150, 'moderate': 150, 'strong': 320}
    cat_label = {
        'strong': r'$r_{\mathrm{mt}} \leq 3$',
        'moderate': r'$r_{\mathrm{mt}} \leq 6$',
        'weak': r'$r_{\mathrm{mt}} \leq 20$',
    }
    box_width = 0.22

    models = list(model_to_results.keys())

    fig, ax = plt.subplots(figsize=(max(8, 2.0 * len(models)), 4.5))

    violin_alpha = 0.6  # flat opacity for all violins (no fading across strength levels)

    for i, model in enumerate(models):
        color = MODEL_TO_COLOR.get(model, gray)
        for cat in categories:
            x = i + cat_offsets[cat]

            # 1. individual models -> violinplot (only if data exists)
            indiv = model_to_results[model]['individual_models'][cat]
            if len(indiv) > 0:
                vp = ax.violinplot(
                    indiv,
                    positions=[x],
                    widths=box_width * 1.6,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                )
                for body in vp['bodies']:
                    body.set(facecolor=color, alpha=violin_alpha, edgecolor='black', linewidth=0.7)

            # 2. ensemble -> distinct marker shape per strength level (full opacity)
            ens = model_to_results[model]['ensemble'].get(cat)
            if ens is not None:
                ax.scatter(
                    x, ens,
                    marker=cat_marker[cat], s=cat_marker_size[cat], color=color, alpha=1.0,
                    edgecolors='black', linewidths=0.7, zorder=5,
                )

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([])
    ax.set_ylabel('Correctly suggested\n$\\mathbf{pre}$-$\\mathbf{fusion}$\nstabilizing mutations\n(total 33)')
    # ax.set_title('Ensemble vs. individual models (weak / moderate / strong)')
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.set_ylim(0, 33)

    # Legends: one for strength (ensemble marker shape), one explaining marker types
    strength_handles = [
        Line2D([0], [0], marker=cat_marker[cat], color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=13, label=cat_label[cat])
        for cat in ['strong', 'moderate', 'weak']
    ]
    marker_handles = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
               markersize=10, label='single models\n(HERMES only)'),
    ]
    leg1 = ax.legend(handles=strength_handles,
                     loc='upper left', bbox_to_anchor=(1.01, 1.0))
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=marker_handles,
                     loc='upper left', bbox_to_anchor=(1.01, 0.6))
    ax.add_artist(leg2)

    # Model legend (colored patches) along the bottom, following make_latex_table.py
    model_handles = [
        Patch(facecolor=MODEL_TO_COLOR[model], edgecolor=MODEL_TO_COLOR[model],
              label=MODEL_TO_PRETTY_NAME[model])
        for model in models
    ]
    leg3 = ax.legend(handles=model_handles, loc='upper center', bbox_to_anchor=(0.5, -0.03),
                     ncol=3, frameon=True)

    # bbox_inches='tight' + bbox_extra_artists keeps all three out-of-axes legends
    # (tight_layout would otherwise clip the right-hand strength/marker legends)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ensemble_plot_antigens.png')
    extra = (leg1, leg2, leg3)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', bbox_extra_artists=extra)
    fig.savefig(out_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight', bbox_extra_artists=extra)
    print(f'Saved plot to {out_path}/.pdf')

