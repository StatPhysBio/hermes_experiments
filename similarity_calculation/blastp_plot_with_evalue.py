import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SIM_BOUNDARIES = [0, 30, 50, 80, 100]


if __name__ == '__main__':

    query_list = ['megascale', 't2837']
    db_list = ['casp12', 'distillation', 'proteinmpnn']
    fontsize = 12  # global font size control

    ncols = len(db_list)
    nrows = len(query_list)
    fig, axs = plt.subplots(ncols=ncols, nrows=nrows, figsize=(ncols * 4, nrows * 3), sharex=True)

    for row, query in enumerate(query_list):

        ylim = [0, 0]

        for col, db in enumerate(db_list):
            ax = axs[row, col]

            df = pd.read_csv(f'{query}_on_{db}__highest_sim_hits.csv')
            is_significant_mask = df['evalue'] < 0.05

            for df_sub, color in [(df[is_significant_mask], 'blue'),
                                  (df[~is_significant_mask], 'red')]:
                ax.hist(df_sub['seq_id_modeq'].values, alpha=0.5, color=color)

                for sim in [30, 50, 80]:
                    ax.axvline(sim, color='black', ls='--', lw=1)

                ylim[1] = max(ylim[1], ax.get_ylim()[1])

            if row == 0:
                ax.set_title(f'database: {db}', fontsize=fontsize)
            elif row == nrows - 1:
                ax.set_xlabel('maximum similarity protein in DB', fontsize=fontsize)

        # --- second pass: set shared ylim and annotate block counts ---------
        for col, db in enumerate(db_list):
            ax = axs[row, col]
            ax.set_ylim(ylim)

            if col != 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f'{query} proteins', fontsize=fontsize)

            ax.tick_params(axis='both', labelsize=fontsize - 2)

            # Re-read to get counts per block
            df = pd.read_csv(f'{query}_on_{db}__highest_sim_hits.csv')
            sig = df['evalue'] < 0.05

            for i in range(len(SIM_BOUNDARIES) - 1):
                lo, hi = SIM_BOUNDARIES[i], SIM_BOUNDARIES[i + 1]
                in_block = (df['seq_id_modeq'] >= lo) & (df['seq_id_modeq'] <= hi if i == len(SIM_BOUNDARIES) - 2 else df['seq_id_modeq'] < hi)
                n_blue = int((in_block & sig).sum())
                n_red = int((in_block & ~sig).sum())

                x_mid = (lo + hi) / 2
                y_top = ylim[1]

                ax.text(x_mid, y_top * 0.95, str(n_blue),
                        ha='center', va='top', fontsize=fontsize - 4,
                        fontweight='bold', color='blue')
                ax.text(x_mid, y_top * 0.85, str(n_red),
                        ha='center', va='top', fontsize=fontsize - 4,
                        fontweight='bold', color='red')

    # --- legend below figure with extra bottom margin -----------------------
    legend_handles = [
        Patch(facecolor='blue', alpha=0.5, label='evalue < 0.05'),
        Patch(facecolor='red', alpha=0.5, label='evalue ≥ 0.05'),
    ]

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.legend(handles=legend_handles,
               loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=2, frameon=False, fontsize=fontsize - 1)

    plt.savefig('blastp_plot_with_evalue.png', dpi=300, bbox_inches='tight')
    plt.savefig('blastp_plot_with_evalue.pdf', bbox_inches='tight')
    plt.close()