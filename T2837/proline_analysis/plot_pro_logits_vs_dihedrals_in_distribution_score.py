import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats

AA_LETTERS = list("GACSPTVDILNMQKEHFRYW")
LOGIT_COLS = [f"logit_{aa}" for aa in AA_LETTERS]


def _point_density(x, y, bins=100):
    """Density per point via 2D histogram bin lookup — O(n + bins²), fast for large n."""
    counts, xedges, yedges = np.histogram2d(x, y, bins=bins)
    xi = np.clip(np.digitize(x, xedges) - 1, 0, bins - 1)
    yi = np.clip(np.digitize(y, yedges) - 1, 0, bins - 1)
    return counts[xi, yi].astype(float)


def prepare_logits_df(path):
    """Return a per-site DataFrame with columns {pdb, chain, resnum, insertion_code, resname (1-letter WT), logit_P}.

    Handles two formats automatically:
    - Hermes  : one row per site, raw logit columns; logit_P is centered against WT.
    - ProteinMPNN: one row per mutation (encoded as e.g. 'M1P'); logit_P = log_p_mt - log_p_wt
                   for the P-target mutation, which is already WT-centered by construction.
    """
    df = pd.read_csv(path)
    if 'mutant' in df.columns:
        df['resname'] = df['mutant'].str[0]
        df['mt_aa']   = df['mutant'].str[-1]
        df['resnum']  = pd.to_numeric(df['mutant'].str[1:-1])
        site_df = df[df['mt_aa'] == 'P'][
            ['pdb', 'chain', 'resnum', 'resname', 'log_p_mt__minus__log_p_wt']
        ].copy()
        site_df = site_df.rename(columns={'log_p_mt__minus__log_p_wt': 'logit_P'})
        site_df['insertion_code'] = ''
        return site_df
    else:
        df['insertion_code'] = df['insertion_code'].fillna('').astype(str).str.strip()
        ref = df.apply(lambda row: row.get(f'logit_{row["resname"]}', np.nan), axis=1)
        df['logit_P'] = df['logit_P'] - ref
        return df[['pdb', 'chain', 'resnum', 'insertion_code', 'resname', 'logit_P']]


if __name__ == '__main__':

    from pathlib import Path

    PA = Path('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/T2837/proline_analysis')

    parser = argparse.ArgumentParser(description='Plot PRO logit vs. HDR percentile.')
    parser.add_argument(
        '--model', default='hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        help='Stem of the hermes_* CSV file (without .csv) in the proline_analysis folder. '
             'E.g. hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
    )
    args = parser.parse_args()

    model_stem    = args.model
    LOGITS_FILE   = PA / f'{model_stem}.csv'
    DIHEDRALS_DIR = PA / 'dihedrals'
    OUT_FILE      = str(PA / f'T2837_pro_logit_vs_hdr__{model_stem}.png')

    df_logits = prepare_logits_df(LOGITS_FILE)

    pdb_ids = set(df_logits['pdb'].unique())
    dihedral_frames = []
    for pdb_id in pdb_ids:
        csv_path = DIHEDRALS_DIR / f'{pdb_id}_dihedrals.csv'
        if csv_path.exists():
            dihedral_frames.append(pd.read_csv(csv_path))
    df_angles = pd.concat(dihedral_frames, ignore_index=True)
    df_angles['insertion_code'] = df_angles['insertion_code'].fillna('').astype(str).str.strip()
    df_angles = df_angles.drop_duplicates(['pdb', 'chain', 'resnum', 'insertion_code'])

    df = pd.merge(df_angles, df_logits, on=['pdb', 'chain', 'resnum', 'insertion_code'], how='inner')
    df = df.rename(columns={'resname_x': 'resname_3letter', 'resname_y': 'resname'})

    # Keep only rows where pro_hdr_percentile is defined (not NaN / empty string)
    df['pro_hdr_percentile'] = pd.to_numeric(df['pro_hdr_percentile'], errors='coerce')
    df['pro_raw_score']      = pd.to_numeric(df['pro_raw_score'],      errors='coerce')
    plot_df = df.dropna(subset=['pro_hdr_percentile', 'pro_raw_score', 'logit_P']).copy()

    # -----------------------------------------------------------------------
    # Shared scatter helper
    # -----------------------------------------------------------------------

    def scatter_panels(ax, y_lim=None):
        x_all    = plot_df['logit_P'].values
        y_all    = plot_df['pro_hdr_percentile'].values
        is_pro   = plot_df['resname'].values == 'P'
        pro_grid = plot_df['pro_grid'].values

        density  = _point_density(x_all, y_all)
        vmin, vmax = density.min(), density.max()

        # Render low-density points first so high-density points appear on top
        order  = np.argsort(density)
        xs, ys, ds = x_all[order], y_all[order], density[order]
        pro_s  = is_pro[order]
        grid_s = pro_grid[order]

        sc = ax.scatter(
            xs[~pro_s], ys[~pro_s], c=ds[~pro_s], cmap='viridis', vmin=vmin, vmax=vmax,
            s=18, alpha=0.6, linewidths=0, rasterized=True,
        )
        for grid_label, marker in [('trans', 'o'), ('cis', 's')]:
            mask = pro_s & (grid_s == grid_label)
            ax.scatter(
                xs[mask], ys[mask], c=ds[mask], cmap='viridis', vmin=vmin, vmax=vmax,
                s=50, marker=marker, alpha=0.9, linewidths=0.5, edgecolors='black', rasterized=True,
            )

        plt.colorbar(sc, ax=ax, label='Local point density', shrink=0.7, pad=0.02)

        r, pval = stats.pearsonr(x_all, y_all)
        slope, intercept, *_ = stats.linregress(x_all, y_all)
        x_fit = np.array([x_all.min(), x_all.max()])
        ax.plot(x_fit, slope * x_fit + intercept, color='black', lw=1.5)

        ax.axhline(0.98,  color='#c0392b', lw=1.0, ls='--', alpha=0.7)
        ax.axhline(0.998, color='#e67e22', lw=1.0, ls=':',  alpha=0.7)
        ax.axvline(0.0, color='#555555', lw=0.7, ls='-', alpha=0.4)
        ax.set_xlabel('Centered logit of PRO (relative to wild type)', fontsize=12)
        ax.set_ylabel('Proline HDR percentile\n(lower = more proline-like backbone)', fontsize=12)
        if y_lim is not None:
            ax.set_ylim(*y_lim)

        handles = [
            mlines.Line2D([], [], color='gray', marker='o', ls='None', ms=5,
                          label='non-PRO wildtype'),
            mlines.Line2D([], [], color='gray', marker='o', ls='None', ms=7,
                          mec='black', mew=0.5, label='PRO wildtype (trans)'),
            mlines.Line2D([], [], color='gray', marker='s', ls='None', ms=7,
                          mec='black', mew=0.5, label='PRO wildtype (cis)'),
            mlines.Line2D([], [], color='black', lw=1.5,
                          label=f'best fit (r = {r:.3f}, p = {pval:.2e})'),
            mlines.Line2D([], [], color='#c0392b', lw=1.0, ls='--', alpha=0.7,
                          label='98% HDR (favored)'),
            mlines.Line2D([], [], color='#e67e22', lw=1.0, ls=':', alpha=0.7,
                          label='99.8% HDR (allowed)'),
        ]
        ax.legend(handles=handles, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18),
                  ncols=3, framealpha=0.85)

    # -----------------------------------------------------------------------
    # Boxplot helper: split by logit_P sign
    # -----------------------------------------------------------------------

    pos_mask = plot_df['logit_P'] > 0
    neg_mask = plot_df['logit_P'] < 0
    group_labels = ['logit_P < 0\n(model prefers WT)', 'logit_P > 0\n(model prefers PRO)']
    group_colors  = ['#4a90d9', '#e05c2e']

    def boxplot_panel(ax, y_lim=None):
        pos_vals = plot_df.loc[pos_mask, 'pro_hdr_percentile'].dropna().values
        neg_vals = plot_df.loc[neg_mask, 'pro_hdr_percentile'].dropna().values

        bp = ax.boxplot(
            [neg_vals, pos_vals],
            tick_labels=group_labels,
            patch_artist=True,
            widths=0.45,
            medianprops=dict(color='black', lw=2),
            whiskerprops=dict(lw=1.2),
            capprops=dict(lw=1.2),
            flierprops=dict(marker='o', markersize=2.5, alpha=0.3, linestyle='none'),
        )
        for patch, color in zip(bp['boxes'], group_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        for i, (vals, color) in enumerate(zip([neg_vals, pos_vals], group_colors), start=1):
            jitter = np.random.default_rng(0).uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals,
                       s=6, alpha=0.25, color=color, linewidths=0, zorder=2, rasterized=True)

        ax.axhline(0.98,  color='#c0392b', lw=1.0, ls='--', alpha=0.5)
        ax.axhline(0.998, color='#e67e22', lw=1.0, ls=':',  alpha=0.5)

        u_stat, pval = stats.mannwhitneyu(neg_vals, pos_vals, alternative='two-sided')
        med_pos, med_neg = np.median(pos_vals), np.median(neg_vals)

        ax.set_ylabel('Proline HDR percentile', fontsize=11)
        if y_lim is not None:
            ax.set_ylim(*y_lim)

        handles = [
            plt.matplotlib.lines.Line2D([0], [0], color='#c0392b', lw=1.0, ls='--', alpha=0.7, label='98% HDR (favored)'),
            plt.matplotlib.lines.Line2D([0], [0], color='#e67e22', lw=1.0, ls=':',  alpha=0.7, label='99.8% HDR (allowed)'),
        ]
        ax.legend(handles=handles, fontsize=9, loc='upper center',
                  bbox_to_anchor=(0.5, -0.16), ncols=2, framealpha=0.85)

        ax.text(0.5, -0.32,
                f'Mann-Whitney U:  p = {pval:.2e}\n'
                f'n(logit<0) = {len(neg_vals)}, median = {med_neg:.4f}     '
                f'n(logit>0) = {len(pos_vals)}, median = {med_pos:.4f}',
                transform=ax.transAxes, ha='center', va='top', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.85))

    # -----------------------------------------------------------------------
    # 1×2 figure: scatter | boxplot
    # -----------------------------------------------------------------------

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    scatter_panels(ax1, y_lim=(-0.02, 1.05))
    ax1.set_title(f'HDR percentile vs. centered PRO logit\n({model_stem})', fontsize=11)

    boxplot_panel(ax2, y_lim=(-0.02, 1.05))
    ax2.set_title(f'HDR percentile by PRO logit group\n({model_stem})', fontsize=11)

    plt.tight_layout()

    fig.savefig(OUT_FILE, dpi=150, bbox_inches='tight')
    print(f'Saved to {OUT_FILE}')
    plt.show()
