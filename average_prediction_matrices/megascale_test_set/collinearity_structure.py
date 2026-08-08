'''
Collinearity structure of the amino-acid properties, WITHIN and ACROSS types.

Two levels matter in this project and they are NOT the same object:

  (1) property VALUES        : 20 amino acids x 50 properties.
      This is what the type-distance matrices D_t are built from
      (directionality_analysis.build_type_distance_matrices), so its collinearity
      is what the Mahalanobis whitening removes.

  (2) property DIFFERENCE features : 380 off-diagonal AA pairs x 50 properties,
      entries |x_a,p - x_b,p|. This is the design matrix of the per-property
      ridge regression, so its collinearity is what makes individual weights
      unstable and motivated the Shapley decomposition.

Outputs:
  collinearity_heatmaps.png   50x50 correlation heatmaps at both levels,
                              ordered by type with block boundaries drawn
  collinearity_summary.png    within/between-type mean |corr|, effective
                              dimensionality per type, and the correlation
                              between the three type-distances (the quantity
                              the PARTIAL Spearman/Mantel controls for)
'''

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from property_importance_analysis import load_property_difference_matrices
from directionality_analysis import (
    load_standardized_property_df, build_type_distance_matrices, IU,
)
from aa_properties.constants import PROP_TYPES, PROP_TYPE_TO_PROPS, PROP_TYPE_TO_COLOR

N_AA = 20

# properties ordered by type, so the blocks are contiguous in every matrix below
ORDERED_PROPS = [p for t in PROP_TYPES for p in PROP_TYPE_TO_PROPS[t]]
BLOCK_SIZES = [len(PROP_TYPE_TO_PROPS[t]) for t in PROP_TYPES]
BOUNDS = np.cumsum([0] + BLOCK_SIZES)          # block boundaries in ORDERED_PROPS


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def value_matrix(norm_type='zscore'):
    '''(20 amino acids x 50 properties) standardized property values.'''
    prop_df = load_standardized_property_df(norm_type=norm_type)
    return prop_df[ORDERED_PROPS].values.astype(float)


def difference_matrix(norm_type='zscore'):
    '''(380 off-diagonal AA pairs x 50 properties) |x_a,p - x_b,p| features.'''
    prop_diff = load_property_difference_matrices(norm_type=norm_type)
    off_diag = ~np.eye(N_AA, dtype=bool)
    return np.column_stack([prop_diff[p].values[off_diag] for p in ORDERED_PROPS])


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def block_mean_abs_corr(C):
    '''
    3x3 matrix of mean |correlation|. Diagonal = WITHIN-type collinearity
    (self-correlations excluded); off-diagonal = ACROSS-type collinearity.
    '''
    out = np.zeros((len(PROP_TYPES), len(PROP_TYPES)))
    A = np.abs(C)
    for i in range(len(PROP_TYPES)):
        for j in range(len(PROP_TYPES)):
            bi = slice(BOUNDS[i], BOUNDS[i + 1])
            bj = slice(BOUNDS[j], BOUNDS[j + 1])
            sub = A[bi, bj]
            if i == j:                       # drop the unit diagonal
                n = sub.shape[0]
                out[i, j] = (sub.sum() - n) / (n * (n - 1)) if n > 1 else np.nan
            else:
                out[i, j] = sub.mean()
    return out


def effective_dimensionality(C):
    '''
    Per type: number of properties, participation ratio
    PR = (sum lambda)^2 / sum lambda^2 (= n if perfectly uncorrelated, 1 if all
    identical), and the number of PCs needed for 90/95/99% of the variance.
    '''
    rows = {}
    for i, t in enumerate(PROP_TYPES):
        b = slice(BOUNDS[i], BOUNDS[i + 1])
        lam = np.linalg.eigvalsh(C[b, b])[::-1]
        lam = np.clip(lam, 0, None)
        pr = lam.sum() ** 2 / np.sum(lam ** 2)
        cum = np.cumsum(lam) / lam.sum()
        rows[t] = dict(
            n=BLOCK_SIZES[i], pr=pr,
            k90=int(np.searchsorted(cum, 0.90) + 1),
            k95=int(np.searchsorted(cum, 0.95) + 1),
            k99=int(np.searchsorted(cum, 0.99) + 1),
            eigs=lam,
        )
    return rows


def type_distance_correlations(norm_type='zscore', pca_var=0.95):
    '''
    Correlation between the three collapsed type-distances D_t over the 190
    unordered AA pairs, for each distance metric. This is the ACROSS-type
    collinearity that the partial Spearman/Mantel analysis controls for.
    '''
    prop_df = load_standardized_property_df(norm_type=norm_type)
    out = {}
    for metric in ('euclidean', 'mahalanobis'):
        d = build_type_distance_matrices(prop_df, distance=metric, pca_var=pca_var)
        V = np.column_stack([d[t][IU] for t in PROP_TYPES])
        out[metric] = dict(
            pearson=np.corrcoef(V, rowvar=False),
            spearman=spearmanr(V).correlation,
        )
    return out


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _corr_heatmap(ax, C, title):
    im = ax.imshow(C, vmin=-1, vmax=1, cmap='RdBu_r', interpolation='nearest')
    for b in BOUNDS[1:-1]:
        ax.axhline(b - 0.5, color='black', linewidth=2.5)
        ax.axvline(b - 0.5, color='black', linewidth=2.5)
    centers = [(BOUNDS[i] + BOUNDS[i + 1] - 1) / 2 for i in range(len(PROP_TYPES))]
    ax.set_xticks(centers)
    ax.set_xticklabels(PROP_TYPES, fontsize=15)
    ax.set_yticks(centers)
    ax.set_yticklabels(PROP_TYPES, fontsize=15, rotation=90, va='center')
    for tick, t in zip(ax.get_xticklabels(), PROP_TYPES):
        tick.set_color(PROP_TYPE_TO_COLOR[t])
    for tick, t in zip(ax.get_yticklabels(), PROP_TYPES):
        tick.set_color(PROP_TYPE_TO_COLOR[t])
    ax.set_title(title, fontsize=17)
    return im


def plot_heatmaps(Cv, Cd, norm_type):
    plt.rcParams.update({'font.size': 15})
    fig, axes = plt.subplots(1, 2, figsize=(19, 9))
    im = _corr_heatmap(axes[0], Cv,
                       'Property VALUES\n(20 amino acids x 50 properties)')
    _corr_heatmap(axes[1], Cd,
                  'Property DIFFERENCE features\n(380 AA pairs x 50 properties)')
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label('Pearson correlation', fontsize=15)
    fig.suptitle(f'Collinearity structure of the amino-acid properties '
                 f'(ordered by type, norm={norm_type})', fontsize=19)
    fig.savefig('collinearity_heatmaps.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved figure to collinearity_heatmaps.png')


def plot_summary(Bv, Bd, eff_v, eff_d, tdist, norm_type):
    plt.rcParams.update({'font.size': 14})
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # --- row 1: within/between-type mean |corr| at both levels ---------------
    for ax, B, name in [(axes[0][0], Bv, 'property VALUES'),
                        (axes[0][1], Bd, 'DIFFERENCE features')]:
        im = ax.imshow(B, vmin=0, vmax=max(Bv.max(), Bd.max()), cmap='viridis')
        for i in range(len(PROP_TYPES)):
            for j in range(len(PROP_TYPES)):
                ax.text(j, i, f'{B[i, j]:.2f}', ha='center', va='center',
                        color='white' if B[i, j] < 0.6 * B.max() else 'black',
                        fontsize=16, fontweight='bold')
        ax.set_xticks(range(len(PROP_TYPES)))
        ax.set_xticklabels(PROP_TYPES, rotation=20, ha='right')
        ax.set_yticks(range(len(PROP_TYPES)))
        ax.set_yticklabels(PROP_TYPES)
        ax.set_title(f'mean |corr| — {name}\n(diagonal = WITHIN type)', fontsize=15)
        fig.colorbar(im, ax=ax, fraction=0.046)

    # --- row 1 col 3: eigenvalue spectra per type (values level) -------------
    ax = axes[0][2]
    for t in PROP_TYPES:
        lam = eff_v[t]['eigs']
        ax.plot(np.arange(1, len(lam) + 1), np.cumsum(lam) / lam.sum(), 'o-',
                color=PROP_TYPE_TO_COLOR[t], label=f"{t} (PR={eff_v[t]['pr']:.1f}/{eff_v[t]['n']})")
    ax.axhline(0.95, color='grey', linestyle='--')
    ax.text(0.02, 0.955, '95%', transform=ax.get_yaxis_transform(), fontsize=12)
    ax.set_xlabel('number of principal components')
    ax.set_ylabel('cumulative variance explained')
    ax.set_title('Redundancy WITHIN each type\n(property values)', fontsize=15)
    ax.legend(fontsize=12)

    # --- row 2 col 1-2: correlation between the three type-DISTANCES --------
    for ax, metric in [(axes[1][0], 'euclidean'), (axes[1][1], 'mahalanobis')]:
        C = tdist[metric]['spearman']
        im = ax.imshow(np.abs(C), vmin=0, vmax=1, cmap='viridis')
        for i in range(len(PROP_TYPES)):
            for j in range(len(PROP_TYPES)):
                ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center',
                        color='white' if abs(C[i, j]) < 0.6 else 'black',
                        fontsize=16, fontweight='bold')
        ax.set_xticks(range(len(PROP_TYPES)))
        ax.set_xticklabels(PROP_TYPES, rotation=20, ha='right')
        ax.set_yticks(range(len(PROP_TYPES)))
        ax.set_yticklabels(PROP_TYPES)
        ax.set_title(f'Spearman corr between type-DISTANCES\n({metric}) — '
                     f'ACROSS-type collinearity', fontsize=15)
        fig.colorbar(im, ax=ax, fraction=0.046)

    # --- row 2 col 3: effective dimensionality bar chart --------------------
    ax = axes[1][2]
    x = np.arange(len(PROP_TYPES))
    width = 0.2
    for k, (key, lab) in enumerate([('n', 'n properties'), ('pr', 'participation ratio'),
                                    ('k95', 'PCs for 95% var')]):
        vals = [eff_v[t][key] for t in PROP_TYPES]
        ax.bar(x + (k - 1) * width, vals, width, label=lab,
               color=['#4c72b0', '#dd8452', '#55a868'][k])
    ax.set_xticks(x)
    ax.set_xticklabels(PROP_TYPES, rotation=20, ha='right')
    ax.set_ylabel('count')
    ax.set_title('Effective dimensionality per type\n(property values)', fontsize=15)
    ax.legend(fontsize=12)

    fig.suptitle(f'Collinearity summary — within and across property types '
                 f'(norm={norm_type})', fontsize=19)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig('collinearity_summary.png', dpi=180)
    plt.close(fig)
    print('Saved figure to collinearity_summary.png')


# ----------------------------------------------------------------------------
def print_report(Bv, Bd, eff_v, eff_d, tdist):
    def show_block(B, name):
        print(f'\n=== mean |corr| — {name} (diagonal = WITHIN type) ===')
        print(f"{'':14s}" + ''.join(f'{t:>14s}' for t in PROP_TYPES))
        for i, t in enumerate(PROP_TYPES):
            print(f'{t:14s}' + ''.join(f'{B[i, j]:>14.3f}' for j in range(len(PROP_TYPES))))

    show_block(Bv, 'property VALUES')
    show_block(Bd, 'DIFFERENCE features')

    for name, eff in [('property VALUES', eff_v), ('DIFFERENCE features', eff_d)]:
        print(f'\n=== effective dimensionality — {name} ===')
        print(f"{'type':14s}{'n':>5s}{'PR':>8s}{'k90':>6s}{'k95':>6s}{'k99':>6s}")
        for t in PROP_TYPES:
            e = eff[t]
            print(f"{t:14s}{e['n']:>5d}{e['pr']:>8.2f}{e['k90']:>6d}{e['k95']:>6d}{e['k99']:>6d}")

    print('\n=== Spearman corr between the three type-DISTANCES (190 AA pairs) ===')
    for metric in tdist:
        C = tdist[metric]['spearman']
        print(f'  {metric}:')
        print(f"{'':16s}" + ''.join(f'{t:>14s}' for t in PROP_TYPES))
        for i, t in enumerate(PROP_TYPES):
            print(f'  {t:14s}' + ''.join(f'{C[i, j]:>14.3f}' for j in range(len(PROP_TYPES))))


if __name__ == '__main__':

    norm_type = 'zscore'
    pca_var = 0.95

    Xv = value_matrix(norm_type)
    Xd = difference_matrix(norm_type)

    Cv = np.corrcoef(Xv, rowvar=False)
    Cd = np.corrcoef(Xd, rowvar=False)

    Bv, Bd = block_mean_abs_corr(Cv), block_mean_abs_corr(Cd)
    eff_v, eff_d = effective_dimensionality(Cv), effective_dimensionality(Cd)
    tdist = type_distance_correlations(norm_type, pca_var)

    print_report(Bv, Bd, eff_v, eff_d, tdist)
    plot_heatmaps(Cv, Cd, norm_type)
    plot_summary(Bv, Bd, eff_v, eff_d, tdist, norm_type)
