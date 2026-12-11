import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch


SIM_BOUNDARIES = [0, 40, 80, 100]

# Region definitions for the casp12-vs-proteinmpnn scatter panel
SCATTER_REGIONS = [
    # (label, x_text, y_text, color,  mask_fn)
    ('both <40%',  15, 5, "#45a762",
     lambda df: (df['sim_casp12'] < 40) & (df['sim_proteinmpnn'] < 40)),
    ('both ≥80%',  90, 80, '#d4a017',
     lambda df: (df['sim_casp12'] >= 80) & (df['sim_proteinmpnn'] >= 80)),
    ('other',      60,  5, '#777777',
     lambda df: ~((df['sim_casp12'] < 40) & (df['sim_proteinmpnn'] < 40)) &
                ~((df['sim_casp12'] >= 80) & (df['sim_proteinmpnn'] >= 80))),
]


def _read_hits(path):
    """Read a BLAST hits table, clipping similarity at 100%.

    `seq_id_modeq` is pident * (length / qlen), which for identical matches can
    land a few 1e-4 above 100 through floating-point rounding. Left unclipped,
    those rows fall outside the top similarity block (`>= 80 & <= 100`) and are
    dropped from the annotated counts entirely.
    """
    df = pd.read_csv(path)
    df['seq_id_modeq'] = df['seq_id_modeq'].clip(upper=100.0)
    return df


def get_num_mutations(query, pdbids):

    if query == 't2837':
        df = pd.read_csv('T2837/T2837_ddg_experimental.csv')
    elif query == 'megascale':
        df = pd.read_csv('megascale_test_set/test_targets.csv')
    else:
        raise ValueError

    return int(sum(df['pdbid'].isin(pdbids)))


if __name__ == '__main__':

    query_list = ['megascale', 't2837']
    db_list = ['casp12', 'distillation', 'proteinmpnn']
    fontsize = 12  # global font size control

    nrows = len(query_list)
    fig = plt.figure(figsize=((len(db_list) + 1) * 2.8, nrows * 2.7))

    # Histogram columns: tight wspace since cols 1-2 have no y-tick labels.
    # Scatter column: separate GridSpec so it gets its own left margin.
    gs_hist = gridspec.GridSpec(nrows, len(db_list), figure=fig,
                                left=0.06, right=0.72, wspace=0.04, hspace=0.40)
    gs_scat = gridspec.GridSpec(nrows, 1, figure=fig,
                                left=0.78, right=0.98, hspace=0.40)

    axs = np.array([[fig.add_subplot(gs_hist[r, c]) for c in range(len(db_list))]
                    for r in range(nrows)])
    axs_sc = [fig.add_subplot(gs_scat[r, 0]) for r in range(nrows)]

    for row, query in enumerate(query_list):

        ylim = [0, 0]

        for col, db in enumerate(db_list):
            ax = axs[row, col]

            df = _read_hits(f'{query}_on_{db}__highest_sim_hits.csv')

            ax.hist(df['seq_id_modeq'].values, alpha=0.5, color='blue')

            for sim in SIM_BOUNDARIES[1:-1]:
                ax.axvline(sim, color='black', ls='--', lw=1)

            ax.set_xlim(-5, 105)
            ylim[1] = max(ylim[1], ax.get_ylim()[1])

            if row == 0:
                ax.set_title(f'database: {db}', fontsize=fontsize)
            if row == nrows - 1:
                ax.set_xlabel('maximum similarity', fontsize=fontsize)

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
            df = _read_hits(f'{query}_on_{db}__highest_sim_hits.csv')

            for i in range(len(SIM_BOUNDARIES) - 1):
                lo, hi = SIM_BOUNDARIES[i], SIM_BOUNDARIES[i + 1]
                in_block = (df['seq_id_modeq'] >= lo) & (df['seq_id_modeq'] <= hi if i == len(SIM_BOUNDARIES) - 2 else df['seq_id_modeq'] < hi)

                n_prots = int(in_block.sum())
                n_muts = get_num_mutations(query, df[in_block]['qseqid'].values)

                x_mid = (lo + hi) / 2
                y_top = ylim[1]

                ax.text(x_mid, y_top * 0.97, f'p: {str(n_prots)}',
                        ha='center', va='top', fontsize=fontsize - 3,
                        fontweight='bold', color='blue')
                ax.text(x_mid, y_top * 0.90, f'm: {str(n_muts)}',
                        ha='center', va='top', fontsize=fontsize - 3,
                        color='black')

        # --- casp12 vs proteinmpnn scatter panel ----------------------------
        ax_sc = axs_sc[row]

        df_c = _read_hits(f'{query}_on_casp12__highest_sim_hits.csv')[['qseqid', 'seq_id_modeq']].rename(columns={'seq_id_modeq': 'sim_casp12'})
        df_p = _read_hits(f'{query}_on_proteinmpnn__highest_sim_hits.csv')[['qseqid', 'seq_id_modeq']].rename(columns={'seq_id_modeq': 'sim_proteinmpnn'})
        df_sc = pd.merge(df_c, df_p, on='qseqid')

        # colour each point by its region
        point_colors = np.full(len(df_sc), SCATTER_REGIONS[2][3], dtype=object)  # default: 'other'
        for label, _, _, color, mask_fn in SCATTER_REGIONS:
            point_colors[mask_fn(df_sc).values] = color

        ax_sc.scatter(df_sc['sim_casp12'], df_sc['sim_proteinmpnn'],
                      c=point_colors, alpha=0.5, s=25, linewidths=0)

        for sim in [40, 80]:
            ax_sc.axvline(sim, color='black', ls='--', lw=1)
            ax_sc.axhline(sim, color='black', ls='--', lw=1)

        ax_sc.set_xlim(-5, 105)
        ax_sc.set_ylim(-5, 105)

        for label, x_txt, y_txt, color, mask_fn in SCATTER_REGIONS:
            mask = mask_fn(df_sc)
            n_prots = int(mask.sum())
            n_muts = get_num_mutations(query, df_sc[mask]['qseqid'].values)
            ax_sc.text(x_txt, y_txt,
                       f'p: {n_prots}\nm: {n_muts}',
                       ha='center', va='center', fontsize=fontsize - 3,
                       color=color, fontweight='bold')

        if row == 0:
            ax_sc.set_title('casp12 vs proteinmpnn', fontsize=fontsize)
        ax_sc.set_xlabel('casp12 similarity', fontsize=fontsize - 1)
        ax_sc.set_ylabel('proteinmpnn similarity', fontsize=fontsize - 1)
        ax_sc.tick_params(axis='both', labelsize=fontsize - 2)

    plt.savefig('blastp_plot.png', dpi=300, bbox_inches='tight')
    plt.savefig('blastp_plot.pdf', bbox_inches='tight')
    plt.close()

