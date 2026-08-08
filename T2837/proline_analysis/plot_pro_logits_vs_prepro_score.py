"""
For each residue i, correlate:
  x  =  WT-centered logit of PRO at position i
  y  =  pre-Pro HDR score (or raw density) of the *preceding* residue (i-1)
         evaluated against rama8000-prepro.data

The pre-Pro distribution captures the backbone angles that the residue
immediately before a proline tends to adopt.  A low HDR percentile for
position i-1 means its (phi, psi) already looks like a pre-Pro residue,
regardless of what amino acid is actually there.
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from pathlib import Path
from scipy import stats

# Reuse grid utilities from compute_dihedrals (same directory)
sys.path.insert(0, str(Path(__file__).parent))
from compute_dihedrals import _parse_grid, _build_hdr_table, _lookup_hdr, _lookup_raw

GRID_DIR      = Path(__file__).parent
PREPRO_PATH   = GRID_DIR / 'rama8000-prepro.data'
DIHEDRALS_DIR = GRID_DIR / 'dihedrals'

parser = argparse.ArgumentParser(description='Plot PRO logit vs. pre-Pro HDR score of preceding residue.')
parser.add_argument(
    '--model', default='hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
    help='Stem of the hermes_* CSV file (without .csv) in the proline_analysis folder. '
         'E.g. hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
)
args = parser.parse_args()

model_stem = args.model
LOGITS     = GRID_DIR / f'{model_stem}.csv'
OUT_FILE   = GRID_DIR / f'T2837_pro_logits_vs_prepro_score__{model_stem}.png'

AA_LETTERS = list("GACSPTVDILNMQKEHFRYW")
LOGIT_COLS = [f'logit_{aa}' for aa in AA_LETTERS]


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


# ---------------------------------------------------------------------------
# Load prepro grid
# ---------------------------------------------------------------------------

prepro_grid = _parse_grid(PREPRO_PATH)
prepro_hdr  = _build_hdr_table(prepro_grid)


# ---------------------------------------------------------------------------
# Load and merge dihedrals + logits
# ---------------------------------------------------------------------------

df_log = prepare_logits_df(LOGITS)

pdb_ids = set(df_log['pdb'].unique())
dihedral_frames = []
for pdb_id in pdb_ids:
    csv_path = DIHEDRALS_DIR / f'{pdb_id}_dihedrals.csv'
    if csv_path.exists():
        dihedral_frames.append(pd.read_csv(csv_path))
df_ang = pd.concat(dihedral_frames, ignore_index=True)
df_ang['insertion_code'] = df_ang['insertion_code'].fillna('').astype(str).str.strip()
df_ang = df_ang.drop_duplicates(['pdb', 'chain', 'resnum', 'insertion_code'])

df = pd.merge(df_ang, df_log, on=['pdb', 'chain', 'resnum', 'insertion_code'], how='inner')
df = df.rename(columns={'resname_x': 'resname_3letter', 'resname_y': 'resname'})


# ---------------------------------------------------------------------------
# For each residue, attach the preceding residue's phi/psi (within chain)
# ---------------------------------------------------------------------------

df = df.sort_values(['chain', 'resnum']).reset_index(drop=True)

df['prev_phi'] = df.groupby('chain')['phi'].shift(1)
df['prev_psi'] = df.groupby('chain')['psi'].shift(1)
df['prev_resname_3letter'] = df.groupby('chain')['resname_3letter'].shift(1)

# Compute prepro HDR percentile and raw score for the preceding residue's angles
df['prepro_hdr_percentile'] = df.apply(
    lambda r: _lookup_hdr(prepro_hdr,  r['prev_phi'], r['prev_psi'])
              if pd.notna(r['prev_phi']) and pd.notna(r['prev_psi']) else np.nan,
    axis=1,
)
df['prepro_raw_score'] = df.apply(
    lambda r: _lookup_raw(prepro_grid, r['prev_phi'], r['prev_psi'])
              if pd.notna(r['prev_phi']) and pd.notna(r['prev_psi']) else np.nan,
    axis=1,
)

df['prepro_hdr_percentile'] = pd.to_numeric(df['prepro_hdr_percentile'], errors='coerce')
df['prepro_raw_score']      = pd.to_numeric(df['prepro_raw_score'],      errors='coerce')

plot_df = df.dropna(subset=['prepro_hdr_percentile', 'prepro_raw_score', 'logit_P']).copy()

print(f"Residues with preceding-residue prepro score: {len(plot_df)}")


# ---------------------------------------------------------------------------
# Shared scatter helper (mirrors plot_pro_logits_vs_dihedrals_in_distribution_score.py)
# ---------------------------------------------------------------------------

def _point_density(x, y, bins=100):
    """Density per point via 2D histogram bin lookup — O(n + bins²), fast for large n."""
    counts, xedges, yedges = np.histogram2d(x, y, bins=bins)
    xi = np.clip(np.digitize(x, xedges) - 1, 0, bins - 1)
    yi = np.clip(np.digitize(y, yedges) - 1, 0, bins - 1)
    return counts[xi, yi].astype(float)


def scatter_panel(ax, y_lim=None):
    x_all  = plot_df['logit_P'].values
    y_all  = plot_df['prepro_hdr_percentile'].values
    is_pro = plot_df['resname'].values == 'P'

    density    = _point_density(x_all, y_all)
    vmin, vmax = density.min(), density.max()

    # Render low-density points first so high-density points appear on top
    order  = np.argsort(density)
    xs, ys, ds = x_all[order], y_all[order], density[order]
    pro_s  = is_pro[order]

    sc = ax.scatter(
        xs[~pro_s], ys[~pro_s], c=ds[~pro_s], cmap='viridis', vmin=vmin, vmax=vmax,
        s=18, alpha=0.6, linewidths=0, rasterized=True,
    )
    ax.scatter(
        xs[pro_s], ys[pro_s], c=ds[pro_s], cmap='viridis', vmin=vmin, vmax=vmax,
        s=50, marker='o', alpha=0.9, linewidths=0.5, edgecolors='black', rasterized=True,
    )

    plt.colorbar(sc, ax=ax, label='Local point density', shrink=0.7, pad=0.02)

    r, pval = stats.pearsonr(x_all, y_all)
    slope, intercept, *_ = stats.linregress(x_all, y_all)
    x_fit = np.array([x_all.min(), x_all.max()])
    ax.plot(x_fit, slope * x_fit + intercept, color='black', lw=1.5)

    ax.axhline(0.98,  color='#c0392b', lw=1.0, ls='--', alpha=0.7)
    ax.axhline(0.998, color='#e67e22', lw=1.0, ls=':',  alpha=0.7)
    ax.axvline(0.0, color='#555555', lw=0.7, ls='-', alpha=0.4)
    ax.set_xlabel('Centered logit of PRO at position i (relative to wild type)', fontsize=11)
    ax.set_ylabel('Pre-Pro HDR percentile of preceding residue i−1\n(lower = more pre-Pro-like backbone)', fontsize=11)
    if y_lim is not None:
        ax.set_ylim(*y_lim)

    handles = [
        mlines.Line2D([], [], color='gray', marker='o', ls='None', ms=5,
                      label='non-PRO wildtype'),
        mlines.Line2D([], [], color='gray', marker='o', ls='None', ms=7,
                      mec='black', mew=0.5, label='PRO wildtype'),
        mlines.Line2D([], [], color='black', lw=1.5,
                      label=f'best fit (r = {r:.3f}, p = {pval:.2e})'),
        mlines.Line2D([], [], color='#c0392b', lw=1.0, ls='--', alpha=0.7,
                      label='98% HDR (favored)'),
        mlines.Line2D([], [], color='#e67e22', lw=1.0, ls=':', alpha=0.7,
                      label='99.8% HDR (allowed)'),
    ]
    ax.legend(handles=handles, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18),
              ncols=3, framealpha=0.85)


# ---------------------------------------------------------------------------
# Plot — 1×2: scatter | boxplot
# ---------------------------------------------------------------------------

pos_mask = plot_df['logit_P'] > 0
neg_mask = plot_df['logit_P'] < 0

group_labels = ['logit_P < 0\n(model prefers WT)', 'logit_P > 0\n(model prefers PRO)']
group_colors = ['#4a90d9', '#e05c2e']

def boxplot_panel(ax, y_lim=None):
    pos_vals = plot_df.loc[pos_mask, 'prepro_hdr_percentile'].dropna().values
    neg_vals = plot_df.loc[neg_mask, 'prepro_hdr_percentile'].dropna().values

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

    ax.set_ylabel('Pre-Pro HDR percentile of preceding residue i−1', fontsize=11)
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


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

scatter_panel(ax1, y_lim=(-0.02, 1.05))
ax1.set_title(f'Pre-Pro HDR percentile (i−1) vs. centered PRO logit (i)\n({model_stem})', fontsize=11)

boxplot_panel(ax2, y_lim=(-0.02, 1.05))
ax2.set_title(f'Pre-Pro HDR percentile by PRO logit group\n({model_stem})', fontsize=11)

plt.tight_layout()
fig.savefig(OUT_FILE, dpi=150, bbox_inches='tight')
print(f'Saved to {OUT_FILE}')
plt.show()
