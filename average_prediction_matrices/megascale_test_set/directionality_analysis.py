'''
Directionality analysis: do amino-acid pairs with higher model-matrix values also
tend to have larger property differences of a given type?

For each property TYPE (electronic / hydrophobic / steric) we collapse its
standardized per-property differences into a single per-pair dissimilarity

    D_t(a, b) = sqrt( sum_{p in type_t} (x_{a,p} - x_{b,p})^2 )

i.e. the Euclidean distance between a and b in that type's standardized subspace.
We then ask whether the model matrix M (a symmetric substitution/(de)stabilization
matrix) is monotonically associated with D_t across amino-acid pairs.

Method (see property_importance_methods.md for the companion regression analysis):
  * Spearman rank correlation between the upper-triangle entries of M and D_t
    (both symmetric -> use unordered pairs only). The SIGN is the "directionality".
  * Significance via a MANTEL permutation test (permute amino-acid labels jointly
    on rows+cols), which respects the non-independence of pairs sharing an AA.
  * A PARTIAL Mantel controlling for the other two type-distances, to isolate a
    type's own (collinearity-adjusted) association.

Outputs:
  directionality_scatter.png   scatter of M vs D_t, one row per model, one col per type
  directionality_summary.png   bar chart of Spearman rho (marginal & partial) with sig stars
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

from property_importance_analysis import get_model_df, AMINOACIDS, pretty
from aa_properties.constants import (
    PROP_TYPES, PROP_TYPE_TO_PROPS, PROP_TYPE_TO_COLOR, ALL_PROPS,
)

N_AA = len(AMINOACIDS)
IU = np.triu_indices(N_AA, k=1)   # unordered off-diagonal pairs (190 of them)


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def load_standardized_property_df(norm_type='zscore'):
    '''
    Per-amino-acid standardized property values (rows in AMINOACIDS order,
    columns = ALL_PROPS), mean-imputed. Mirrors the normalization used in
    property_importance_analysis.load_property_difference_matrices, but returns
    the values themselves (needed for the within-type covariance / whitening).
    '''
    prop_df = pd.read_csv('../aa_properties/aminoacid_properties.csv', index_col='abbr')
    prop_df = prop_df[ALL_PROPS]

    if norm_type == 'minmax':
        prop_df = (prop_df - prop_df.min()) / (prop_df.max() - prop_df.min())
    elif norm_type == 'zscore':
        prop_df = (prop_df - prop_df.mean()) / prop_df.std()
    elif norm_type == 'iqr':
        prop_df = (prop_df - prop_df.median()) / (prop_df.quantile(0.75) - prop_df.quantile(0.25))
    else:
        raise ValueError(f"Unrecognized norm_type {norm_type}.")

    prop_df = prop_df.fillna(prop_df.mean())
    return prop_df.loc[list(AMINOACIDS)]


def _pairwise_distances(coords):
    '''Euclidean distance matrix from an (n_aa x k) coordinate array.'''
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def build_type_distance_matrices(prop_df, distance='euclidean', pca_var=0.95):
    '''
    Collapse each property type into a single 20x20 dissimilarity matrix.

    distance='euclidean':
        plain Euclidean distance in the type's standardized subspace. Simple, but
        implicitly up-weights whichever sub-dimension is measured by the most
        (correlated) properties -> the distance is tilted by within-type collinearity.

    distance='mahalanobis':
        PCA-truncated whitening within each type. Take the top principal components
        explaining `pca_var` of the block's variance, standardize each to unit
        variance, and use Euclidean distance on those. This equals the Mahalanobis
        distance restricted to the reliable directions, so every *independent*
        dimension of the type contributes equally and redundant descriptors no
        longer dominate. Truncation avoids the near-singular tiny eigenvalues that
        a raw covariance inverse would blow up (20 amino acids, ~15-18 properties).
    '''
    type_to_dist = {}
    for ptype in PROP_TYPES:
        Xt = prop_df[PROP_TYPE_TO_PROPS[ptype]].values.astype(float)  # (20, n_t)
        Xc = Xt - Xt.mean(axis=0)

        if distance == 'euclidean':
            coords = Xc
        elif distance == 'mahalanobis':
            U, S, _ = np.linalg.svd(Xc, full_matrices=False)
            cum = np.cumsum(S ** 2) / np.sum(S ** 2)
            k = int(np.searchsorted(cum, pca_var) + 1)
            # whitened scores of the kept PCs: each column has unit variance,
            # so Euclidean distance here == Mahalanobis distance on the top-k PCs.
            coords = U[:, :k] * np.sqrt(Xc.shape[0] - 1)
        else:
            raise ValueError(f"Unrecognized distance {distance!r}. "
                             f"Use 'euclidean' or 'mahalanobis'.")

        type_to_dist[ptype] = _pairwise_distances(coords)
    return type_to_dist


def _perm_matrix(M, perm):
    '''Relabel amino acids: permute rows and columns jointly.'''
    return M[np.ix_(perm, perm)]


def _pearson(u, v):
    u = u - u.mean()
    v = v - v.mean()
    denom = np.sqrt((u @ u) * (v @ v))
    return (u @ v) / denom if denom > 0 else np.nan


def _resid_maker(control_vecs, n):
    '''
    Residual-projection matrix P = I - C (C^T C)^-1 C^T for the (rank-transformed)
    control vectors plus an intercept. P @ v removes the linear part explained by
    the controls. Used for partial (Spearman) correlations.
    '''
    C = np.column_stack([rankdata(c) for c in control_vecs] + [np.ones(n)])
    P = np.eye(n) - C @ np.linalg.pinv(C.T @ C) @ C.T
    return P


def mantel_spearman(A, B, mask, n_perm, rng):
    '''
    Marginal Mantel test: Spearman rho between upper-triangle entries of A and B,
    with a two-sided permutation p-value from relabelling amino acids in B.
    `mask` selects finite pairs (fixed across permutations because only B is
    relabelled and B is fully observed).
    '''
    a = A[IU][mask]
    ra = rankdata(a)
    r_obs = _pearson(ra, rankdata(B[IU][mask]))

    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(N_AA)
        rb = rankdata(_perm_matrix(B, perm)[IU][mask])
        if abs(_pearson(ra, rb)) >= abs(r_obs) - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return r_obs, p


def partial_mantel_spearman(A, B, controls, mask, n_perm, rng):
    '''
    Partial Mantel test: partial Spearman rho between A and B controlling for the
    `controls` distance matrices, with a two-sided permutation p-value from
    relabelling amino acids in B. Everything but B is fixed, so the residual
    projector P and the residualized A are precomputed once.
    '''
    a = A[IU][mask]
    control_vecs = [C[IU][mask] for C in controls]
    n = a.size
    P = _resid_maker(control_vecs, n)

    rx = P @ rankdata(a)
    r_obs = _pearson(rx, P @ rankdata(B[IU][mask]))

    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(N_AA)
        ry = P @ rankdata(_perm_matrix(B, perm)[IU][mask])
        if abs(_pearson(rx, ry)) >= abs(r_obs) - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return r_obs, p


def _stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyze(models, matrix_type, loc, norm_type='zscore', distance='euclidean',
            pca_var=0.95, n_perm=4999, seed=0):
    prop_df = load_standardized_property_df(norm_type=norm_type)
    type_to_dist = build_type_distance_matrices(prop_df, distance=distance,
                                                pca_var=pca_var)
    rng = np.random.default_rng(seed)

    results = {}   # model -> type -> dict(rho, p, rho_partial, p_partial)
    for model in models:
        M = get_model_df(model, matrix_type, loc).values.astype(float)
        # finite off-diagonal pairs (some model matrices miss a few substitutions)
        mask = np.isfinite(M[IU])

        results[model] = {}
        for ptype in PROP_TYPES:
            D = type_to_dist[ptype]
            others = [type_to_dist[o] for o in PROP_TYPES if o != ptype]

            rho, p = mantel_spearman(M, D, mask, n_perm, rng)
            rho_p, p_p = partial_mantel_spearman(M, D, others, mask, n_perm, rng)
            results[model][ptype] = dict(rho=rho, p=p, rho_partial=rho_p, p_partial=p_p)

    return results, type_to_dist


def print_table(results):
    print(f"\n{'model':<45} {'type':<12} {'rho':>7} {'p':>8}   "
          f"{'rho|others':>10} {'p':>8}")
    for model, per_type in results.items():
        for ptype in PROP_TYPES:
            r = per_type[ptype]
            print(f"{model:<45} {ptype:<12} {r['rho']:>7.3f} {r['p']:>8.4f} {_stars(r['p']):>4}  "
                  f"{r['rho_partial']:>10.3f} {r['p_partial']:>8.4f} {_stars(r['p_partial']):>4}")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_scatter_grid(models, results, type_to_dist, matrix_type, loc, norm_type):
    plt.rcParams.update({'font.size': 15})
    n_rows, n_cols = len(models), len(PROP_TYPES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.4 * n_rows),
                             squeeze=False)

    for i, model in enumerate(models):
        M = get_model_df(model, matrix_type, loc).values.astype(float)
        for j, ptype in enumerate(PROP_TYPES):
            ax = axes[i][j]
            x = type_to_dist[ptype][IU]
            y = M[IU]
            m = np.isfinite(x) & np.isfinite(y)
            x, y = x[m], y[m]
            ax.scatter(x, y, s=14, alpha=0.5, color=PROP_TYPE_TO_COLOR[ptype],
                       edgecolors='none')

            # linear guide line (visual only; stats are rank-based)
            if x.size > 2:
                b1, b0 = np.polyfit(x, y, 1)
                xs = np.array([x.min(), x.max()])
                ax.plot(xs, b0 + b1 * xs, color='black', linewidth=1)

            r = results[model][ptype]
            ax.set_title(rf"$\rho$={r['rho']:.2f} ({_stars(r['p'])}) | "
                         rf"partial={r['rho_partial']:.2f} ({_stars(r['p_partial'])})",
                         fontsize=14)
            if i == n_rows - 1:
                ax.set_xlabel(f'{ptype} distance $D_t$', fontsize=15)
            if j == 0:
                ax.set_ylabel(f'{pretty(model)}\nmatrix value', fontsize=13)

    fig.suptitle(f'Directionality: model matrix vs property-type distance '
                 f'({matrix_type}, loc={loc}, norm={norm_type})', fontsize=18)
    fig.tight_layout()
    fig.savefig('directionality_scatter.png', dpi=200)
    print("Saved figure to directionality_scatter.png")


def plot_summary_bars(models, results, matrix_type, loc, norm_type, distance='euclidean'):
    plt.rcParams.update({'font.size': 18})
    x = np.arange(len(models))
    width = 0.8 / len(PROP_TYPES)

    fig, (ax_m, ax_p) = plt.subplots(2, 1, figsize=(2.1 * len(models) + 5, 13),
                                     sharex=True)

    for ax, key, pkey, title in [
        (ax_m, 'rho', 'p', r'Marginal Spearman $\rho$ (M vs type distance)'),
        (ax_p, 'rho_partial', 'p_partial',
         r'Partial Spearman $\rho$ (controlling for the other two types)'),
    ]:
        for k, ptype in enumerate(PROP_TYPES):
            offset = (k - (len(PROP_TYPES) - 1) / 2) * width
            vals = [results[m][ptype][key] for m in models]
            ps = [results[m][ptype][pkey] for m in models]
            bars = ax.bar(x + offset, vals, width, label=ptype,
                          color=PROP_TYPE_TO_COLOR[ptype])
            for b, v, pv in zip(bars, vals, ps):
                star = _stars(pv)
                if star != 'ns':
                    va = 'bottom' if v >= 0 else 'top'
                    ax.text(b.get_x() + b.get_width() / 2,
                            v + (0.01 if v >= 0 else -0.01),
                            star, ha='center', va=va, fontsize=17, fontweight='bold')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylabel(r'Spearman $\rho$')
        ax.set_title(title)

    ax_m.legend(title='property type', loc='upper left', bbox_to_anchor=(1.01, 1.0))
    ax_p.set_xticks(x)
    ax_p.set_xticklabels([pretty(m) for m in models], rotation=30, ha='right', fontsize=16)

    fig.suptitle(f'Directionality summary ({matrix_type}, loc={loc}, norm={norm_type}, '
                 f'distance={distance})')
    fig.tight_layout()
    fig.savefig(f'directionality_summary_{distance}.png', dpi=200)
    print(f"Saved figure to directionality_summary_{distance}.png")


def plot_distance_robustness(models, results_by_distance, matrix_type, loc, norm_type):
    '''
    Robustness check: are the correlations the same whether the type distance is
    plain Euclidean or within-type-whitened (Mahalanobis)? Scatter one metric
    against the other for every (model, type); points near the y=x line mean the
    conclusion does not depend on how within-type collinearity is treated.
    '''
    plt.rcParams.update({'font.size': 17})
    res_e = results_by_distance['euclidean']
    res_m = results_by_distance['mahalanobis']

    fig, (ax_marg, ax_part) = plt.subplots(1, 2, figsize=(16, 7.6))
    for ax, key, title in [
        (ax_marg, 'rho', r'Marginal Spearman $\rho$'),
        (ax_part, 'rho_partial', r'Partial Spearman $\rho$'),
    ]:
        for ptype in PROP_TYPES:
            xe = [res_e[m][ptype][key] for m in models]
            ym = [res_m[m][ptype][key] for m in models]
            ax.scatter(xe, ym, s=55, color=PROP_TYPE_TO_COLOR[ptype],
                       label=ptype, edgecolors='black', linewidths=0.4)
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color='grey', linestyle='--', linewidth=1)
        ax.axhline(0, color='black', linewidth=0.6)
        ax.axvline(0, color='black', linewidth=0.6)
        ax.set_xlabel(r'Euclidean distance $\rho$')
        ax.set_ylabel(r'Mahalanobis (whitened) distance $\rho$')
        ax.set_title(title)
        ax.set_aspect('equal', adjustable='datalim')
    ax_marg.legend(title='property type', fontsize=14)

    fig.suptitle(f'Within-type collinearity robustness: Euclidean vs whitened distance '
                 f'({matrix_type}, loc={loc}, norm={norm_type})')
    fig.tight_layout()
    fig.savefig('directionality_distance_robustness.png', dpi=200)
    print("Saved figure to directionality_distance_robustness.png")


if __name__ == '__main__':

    norm_type = 'zscore'
    matrix_type = 'mean_of_abs_symmetric'
    loc = 'all'
    n_perm = 4999
    pca_var = 0.95          # variance kept per type for the whitened (mahalanobis) distance

    models = ['blosum62', 'neg_ddg', 'proteinmpnn_v_48_030', 'hermes_py_050',
              'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
              'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
              'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']

    results_by_distance = {}
    for distance in ('euclidean', 'mahalanobis'):
        print(f"\n########## distance = {distance} ##########")
        results, type_to_dist = analyze(models, matrix_type, loc, norm_type=norm_type,
                                        distance=distance, pca_var=pca_var, n_perm=n_perm)
        print_table(results)
        results_by_distance[distance] = results
        if distance == 'euclidean':
            plot_scatter_grid(models, results, type_to_dist, matrix_type, loc, norm_type)
        plot_summary_bars(models, results, matrix_type, loc, norm_type, distance=distance)

    # side-by-side robustness comparison of the two distances
    plot_distance_robustness(models, results_by_distance, matrix_type, loc, norm_type)
