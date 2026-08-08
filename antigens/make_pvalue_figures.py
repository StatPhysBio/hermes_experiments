
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns



MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN\n(+ Megascale)',

    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_050': 'HERMES'+r'-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES'+r'-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+'\n+ cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+'\n+ Megascale',

    'rosetta': r'Rosetta',

    'B62 rank': 'BLOSUM62',
}


def plot_p_values_multiple(
    p_values_dfs,
    titles=None,
    output_prefix="pvalues_vs_random",
    suptitle=r"p-values for binomial test vs. $\bf random$ predictions",
):
    """
    Parameters
    ----------
    p_values_dfs : list of pd.DataFrame
        Each dataframe must have the same 'model' column and p-value columns.
    titles : list of str, optional
        Titles for each heatmap.
    output_prefix : str
        Prefix for saved figure files.
    """

    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    # ---- configuration ----
    columns = list(p_values_dfs[0].columns)
    columns = [c for c in columns if 'p_value_corrected_max_mt_rank' in c]

    column_to_pretty_name = {
        'p_value_corrected_max_mt_rank_3': 'Strong',
        'p_value_corrected_max_mt_rank_6': 'Moderate',
        'p_value_corrected_max_mt_rank_20': 'Weak',
    }
    columns_pretty = [column_to_pretty_name[c] for c in columns]

    alpha_low = 0.01
    alpha_high = 0.05

    cmap = ListedColormap(["lightgrey", "gold", "mediumseagreen"])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    if titles is None:
        titles = [None] * len(p_values_dfs)

    # ---- shared model ordering ----
    models = p_values_dfs[0]['model'].values
    yticklabels = [MODEL_TO_PRETTY_NAME[m] for m in models]

    # ---- figure / axes ----
    n_plots = len(p_values_dfs)
    fig, axes = plt.subplots(
        1,
        n_plots,
        figsize=(1.90 * n_plots + 1.2, len(models) * 0.9),
        sharey=True
    )

    if n_plots == 1:
        axes = [axes]

    # ---- plotting loop ----
    for ax, df, title in zip(axes, p_values_dfs, titles):

        p_value_matrix = np.full((len(models), len(columns)), np.nan)

        for row, model in enumerate(models):
            for col, column in enumerate(columns):
                if model in df['model'].values:
                    p_value_matrix[row, col] = (
                        df.loc[df['model'] == model, column].iloc[0]
                    )

        levels = np.zeros_like(p_value_matrix, dtype=float)
        levels[(p_value_matrix < alpha_high) & (p_value_matrix >= alpha_low)] = 1
        levels[p_value_matrix < alpha_low] = 2
        levels = np.where(np.isnan(p_value_matrix), np.nan, levels)

        sns.heatmap(
            levels,
            ax=ax,
            yticklabels=yticklabels,
            xticklabels=columns_pretty,
            annot=p_value_matrix,
            fmt=".2f",
            cmap=cmap,
            norm=norm,
            cbar=False,
            annot_kws={"size": 13},
        )

        ax.tick_params(axis="x", rotation=60, labelsize=15)
        ax.tick_params(axis="y", rotation=0, labelsize=15)

        if title is not None:
            ax.set_title(title, fontsize=16)

    fig.suptitle(
        suptitle,
        fontsize=23,
        y=1.00,
        x=0.60
    )

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", dpi=300, bbox_inches="tight")
    plt.close()



if __name__ == "__main__":

    plot_p_values_multiple([
        pd.read_csv('antigen_table_pvalues_against_random.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_rosetta_found.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_remaining.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_has_struc_neigh.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_no_struc_neigh.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_for_subset_cavity-filling.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_for_subset_electrostatic.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_for_subset_proline.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_random_for_subset_synergistic.tsv', sep='\t'),
    ],
    titles=[
        'All',
        'Found by\nRosetta',
        'Not\nFound by\nRosetta',
        'With\nNeighbors',
        'Without\nNeighbors',
        'Cavity-Filling',
        'Electrostatic',
        'Proline',
        'Synergistic',
    ],
    output_prefix="pvalues_vs_random",
    suptitle=r"p-values for binomial test vs. $\bf random$ predictions")

    plot_p_values_multiple([
        pd.read_csv('antigen_table_pvalues_against_blosum62.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_rosetta_found.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_remaining.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_has_struc_neigh.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_no_struc_neigh.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_for_subset_cavity-filling.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_for_subset_electrostatic.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_for_subset_proline.tsv', sep='\t'),
        pd.read_csv('antigen_table_pvalues_against_blosum62_for_subset_synergistic.tsv', sep='\t'),
    ],
    titles=[
        'All',
        'Found by\nRosetta',
        'Not\nFound by\nRosetta',
        'With\nNeighbors',
        'Without\nNeighbors',
        'Cavity-Filling',
        'Electrostatic',
        'Proline',
        'Synergistic',
    ],
    output_prefix="pvalues_vs_blosum62",
    suptitle=r"p-values for binomial test vs. $\bf BLOSUM62$ predictions")
