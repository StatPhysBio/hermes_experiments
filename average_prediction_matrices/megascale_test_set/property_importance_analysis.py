
import os
import numpy as np
import pandas as pd

import sys
sys.path.append('..')
from aa_properties.constants import HYDROPHOBIC_PROPS, STERIC_PROPS, ELECTRONIC_PROPS, PROP_TYPE_TO_PROPS, PROP_TYPES, ALL_PROPS, PROP_TYPE_TO_COLOR

from typing import Dict


AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'


MODEL_TO_PRETTY_NAME = {
    'blosum62': 'BLOSUM62',
    'neg_ddg': r'$-\Delta \Delta G$ in Megascale',
    'thermompnn': 'ThermoMPNN (+ Megascale)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50 + Megascale',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',
}


def pretty(model):
    '''Display name for a model; falls back to the raw key if not in the map.'''
    return MODEL_TO_PRETTY_NAME.get(model, model)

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


def reorder_matrix(df_matrix, aminoacids: str = AMINOACIDS, set_diagonal_to_zero: bool = False): # diagonal should be zero for all models except for BLOSUM62, sometimes previous processing made it be nan
    df_matrix =  df_matrix.loc[list(aminoacids), list(aminoacids)]

    if set_diagonal_to_zero:
        for i in range(20):
            df_matrix.iloc[i, i] = 0.0
    
    return df_matrix

def get_model_df(model, matrix_type=None, loc=None):
    '''
    location can be: [all, surface, core, interface]
    '''

    if model == 'blosum62':
        matrix_df = pd.DataFrame(BLOSUM62, dtype=float)
        set_diagonal_to_zero = False
    elif model == 'neg_ddg':
        matrix_df = pd.read_csv(f'./{matrix_type}/{loc}/matrices/{model}.csv', index_col=0)
        set_diagonal_to_zero = True # since from the data it's nan as there aren't any examples
    else:
        matrix_df = pd.read_csv(f'./{matrix_type}/{loc}/matrices/{model}.csv', index_col=0)
        set_diagonal_to_zero = True

    return reorder_matrix(matrix_df, set_diagonal_to_zero=set_diagonal_to_zero)


def load_property_difference_matrices(norm_type: str = 'minmax', use_abs: bool = True) -> Dict[str, pd.DataFrame]:

    prop_df = pd.read_csv(f'../aa_properties/aminoacid_properties.csv', index_col='abbr')
    prop_df = prop_df[ALL_PROPS]

    # normalize columns
    if norm_type == 'minmax':
        prop_df = (prop_df - prop_df.min()) / (prop_df.max() - prop_df.min())
    elif norm_type == 'zscore':
        prop_df = (prop_df - prop_df.mean()) / prop_df.std()
    elif norm_type == 'iqr':
        prop_df = (prop_df - prop_df.median()) / (prop_df.quantile(0.75) - prop_df.quantile(0.25))
    else:
        raise ValueError(f"Unrecognized norm_type {norm_type}.")

    # if a property value is NaN, replace it with the mean value in the column
    prop_df = prop_df.fillna(prop_df.mean())

    # compute absolute differences
    matrices = {}
    for prop in prop_df.columns:
        prop_values = dict(zip(prop_df.index.values, prop_df[prop].values))
        matrix = np.full((20, 20), np.nan)
        for i, aa1 in enumerate(AMINOACIDS):
            for j, aa2 in enumerate(AMINOACIDS):
                diff = prop_values[aa2] - prop_values[aa1]
                if use_abs:
                    diff = np.abs(diff)
                matrix[i, j] = np.abs(diff)
        
        matrices[prop] = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))

    return matrices


def _fit_ols(X, y, fit_intercept):
    '''Plain OLS. Returns (weights, intercept) in the original feature space.'''
    if fit_intercept:
        X_design = np.column_stack([X, np.ones(X.shape[0])])
        coef, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
        return coef[:-1], coef[-1]
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coef, 0.0


def _fit_ridge(X, y, fit_intercept, alpha):
    '''
    Ridge (L2) regression. Features are standardized so the penalty is applied
    fairly across properties; weights are mapped back to the original (un-scaled)
    feature space so they stay comparable to the OLS/PCA outputs. The intercept
    is never penalized.
    '''
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    if fit_intercept:
        mu = X.mean(axis=0)
        ybar = y.mean()
    else:
        mu = np.zeros(X.shape[1])
        ybar = 0.0

    Z = (X - mu) / sd                       # standardized design
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (y - ybar))
    weights = b / sd                        # back to original feature units
    intercept = ybar - mu @ weights         # == 0 when not fit_intercept
    return weights, intercept


def _fit_pca_by_type(X, y, fit_intercept, pca_var, verbose=True):
    '''
    Principal-component regression applied *within each property type* to strip
    out within-type collinearity. Each type block is standardized, reduced to the
    top principal components explaining `pca_var` of that block's variance, and
    the target is regressed on the retained components. The fitted coefficients
    are projected back to the original per-property space so the returned weights
    stay length-len(ALL_PROPS) and remain plottable/comparable.
    '''
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    if fit_intercept:
        mu = X.mean(axis=0)
        ybar = y.mean()
    else:
        mu = np.zeros(X.shape[1])
        ybar = 0.0

    Z = (X - mu) / sd

    prop_index = {p: i for i, p in enumerate(ALL_PROPS)}
    n_props = len(ALL_PROPS)

    V_global = np.zeros((n_props, 0))   # block-diagonal loadings (n_props x total_k)
    scores = []                         # component scores, concatenated across types
    kept_per_type = {}
    for ptype in PROP_TYPES:
        idx = [prop_index[p] for p in PROP_TYPE_TO_PROPS[ptype]]
        Zt = Z[:, idx]
        _, s, Vt = np.linalg.svd(Zt, full_matrices=False)
        cum = np.cumsum(s ** 2) / np.sum(s ** 2)
        k = int(np.searchsorted(cum, pca_var) + 1)
        kept_per_type[ptype] = (k, len(idx))

        Vk = Vt[:k].T                   # (len(idx) x k) loadings
        scores.append(Zt @ Vk)          # (n x k) scores
        block = np.zeros((n_props, k))
        block[idx, :] = Vk
        V_global = np.column_stack([V_global, block])

    S = np.column_stack(scores)         # (n x total_k) orthogonal-ish components
    b, _, _, _ = np.linalg.lstsq(S, y - ybar, rcond=None)   # weight per component

    weights_std = V_global @ b          # back to standardized feature space
    weights = weights_std / sd          # back to original feature units
    intercept = ybar - mu @ weights

    if verbose:
        kept_str = ', '.join(f'{t}:{k}/{n}' for t, (k, n) in kept_per_type.items())
        print(f"  PCA components kept per type (var>={pca_var}): {kept_str}")
    return weights, intercept


def _fit(X, y, fit_intercept, method, ridge_alpha=1.0, pca_var=0.95, verbose=True):
    '''Dispatch to the requested fitting backend. Returns (weights, intercept).'''
    if method == 'ols':
        return _fit_ols(X, y, fit_intercept)
    elif method == 'ridge':
        return _fit_ridge(X, y, fit_intercept, ridge_alpha)
    elif method == 'pca':
        return _fit_pca_by_type(X, y, fit_intercept, pca_var, verbose=verbose)
    raise ValueError(f"Unrecognized method {method!r}. Use 'ols', 'ridge', or 'pca'.")


def _r2(X, y, weights, intercept):
    y_pred = X @ weights + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def build_xy(prop_to_prop_diff_df, model_df, normalize_target=None, verbose=True):
    '''
    Build the regression design matrix X (n_pairs x n_props) and target y from
    the off-diagonal (non-self) amino-acid substitutions, dropping the minimum
    number of pairs needed for a fully-observed (NaN-free) problem.

    `normalize_target` puts the target on a common, unitless scale so the learned
    weights are comparable across models:
      'zscore' -> (y - mean) / std   (standardized coefficients; use fit_intercept=True)
      'std'    ->  y / std           (scale only, preserves the zero / sign)
      None     ->  raw target
    Statistics are computed over the same off-diagonal, NaN-filtered entries used
    in the fit.
    '''
    # exclude the diagonal (self-substitutions), which is zero on both sides
    # and would only add trivial rows to the regression.
    off_diag = ~np.eye(20, dtype=bool)

    X = np.column_stack([
        prop_to_prop_diff_df[p].values[off_diag] for p in ALL_PROPS
    ])
    y = model_df.values[off_diag]

    # Robustness to NaNs: keep every training point (amino-acid pair) whose
    # target and *all* property differences are finite. This complete-case
    # (listwise) deletion drops the minimum number of points possible while
    # still fitting one weight per property on a fully-observed design matrix.
    finite_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    n_dropped = finite_mask.size - int(finite_mask.sum())
    if n_dropped > 0 and verbose:
        print(f"Excluding {n_dropped} / {finite_mask.size} training points "
              f"containing NaNs ({int(finite_mask.sum())} kept).")

    X = X[finite_mask]
    y = y[finite_mask]

    if normalize_target == 'zscore':
        y = (y - y.mean()) / y.std()
    elif normalize_target == 'std':
        y = y / y.std()
    elif normalize_target not in (None, 'none'):
        raise ValueError(f"Unrecognized normalize_target {normalize_target!r}. "
                         f"Use 'zscore', 'std', or None.")

    return X, y


def perform_linear_regression(prop_to_prop_diff_df, model_df, fit_intercept=True,
                              method='ols', ridge_alpha=1.0, pca_var=0.95,
                              normalize_target='zscore'):
    ## ------------------------------------------------------------------
    ## Simple linear regression:
    ##   model_df[i, j] ~ intercept + sum_p  w_p * |prop_p(i) - prop_p(j)|
    ## one learned weight w_p per property.
    ##
    ## `method` controls how within-/between-property collinearity is handled:
    ##   'ols'   -> plain least squares (weights can be unstable if collinear)
    ##   'ridge' -> L2-penalized; shrinks & shares credit across correlated props
    ##   'pca'   -> principal-component regression within each property type,
    ##              projected back to per-property weights (removes within-type
    ##              correlation structure / reduces effective dimensionality)
    ## ------------------------------------------------------------------
    X, y = build_xy(prop_to_prop_diff_df, model_df, normalize_target=normalize_target)

    weights, intercept = _fit(X, y, fit_intercept, method, ridge_alpha, pca_var)

    r2 = _r2(X, y, weights, intercept)
    print(f"[{method}] Regression R^2 = {r2:.4f}  (intercept = {intercept:.4f})")

    return weights, r2


def plot_learned_property_weights(model_to_weights_and_r2):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.size': 14})

    ## ------------------------------------------------------------------
    ## Figure: learned per-property weights for all models, colored by
    ## property type. One subplot per model, all sharing the y-axis.
    ## ------------------------------------------------------------------
    prop_to_type = {
        p: ptype for ptype, plist in PROP_TYPE_TO_PROPS.items() for p in plist
    }
    colors = [PROP_TYPE_TO_COLOR[prop_to_type[p]] for p in ALL_PROPS]

    models = list(model_to_weights_and_r2.keys())
    n_models = len(models)

    fig, axes = plt.subplots(
        n_models, 1, figsize=(14, 3 * n_models), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, model_name in zip(axes, models):
        weights, r2 = model_to_weights_and_r2[model_name]
        ax.bar(range(len(ALL_PROPS)), weights, color=colors)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylabel('learned weight')
        ax.set_title(f'{pretty(model_name)}  (R$^2$={r2:.3f})')

        # ax.set_ylim(-8, 8)

    # x tick labels only on the bottom (shared) axis
    axes[-1].set_xticks(range(len(ALL_PROPS)))
    axes[-1].set_xticklabels(ALL_PROPS, rotation=90, fontsize=11)

    # legend for property types
    legend_handles = [
        Patch(color=PROP_TYPE_TO_COLOR[ptype], label=ptype) for ptype in PROP_TYPES
    ]
    axes[0].legend(handles=legend_handles, title='property type')

    fig.suptitle(
        f'Per-property regression weights '
        f'({matrix_type}, loc={loc}, norm={norm_type}, method={method}, use_abs={use_abs})'
    )
    fig.tight_layout()
    fig.savefig('property_importance_weights.png', dpi=200)
    print("Saved figure to property_importance_weights.png")


def compare_methods(prop_to_prop_diff_df, models, fit_intercept=True,
                    methods=('ols', 'ridge', 'pca'), ridge_alpha=1.0, pca_var=0.95,
                    normalize_target='zscore', n_boot=200, seed=0):
    '''
    Compare fitting methods on two axes:
      * fit quality  -> in-sample R^2
      * weight stability -> mean bootstrap std of the per-property weights
        (rows resampled with replacement `n_boot` times). Higher instability
        means the weights are being pushed around by collinearity/noise, which
        is exactly what ridge/pca are meant to tame.
    Prints a table and saves a two-panel bar-chart figure.
    '''
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 14})

    rng = np.random.default_rng(seed)

    r2_tab = {}       # (model, method) -> R^2
    instab_tab = {}   # (model, method) -> mean bootstrap std of weights
    for model in models:
        model_df = get_model_df(model, matrix_type, loc)
        X, y = build_xy(prop_to_prop_diff_df, model_df,
                        normalize_target=normalize_target, verbose=False)
        n = X.shape[0]

        for method in methods:
            w, b = _fit(X, y, fit_intercept, method, ridge_alpha, pca_var, verbose=False)
            r2_tab[(model, method)] = _r2(X, y, w, b)

            boot_w = np.empty((n_boot, len(ALL_PROPS)))
            for k in range(n_boot):
                idx = rng.integers(0, n, n)
                wb, _ = _fit(X[idx], y[idx], fit_intercept, method,
                             ridge_alpha, pca_var, verbose=False)
                boot_w[k] = wb
            instab_tab[(model, method)] = boot_w.std(axis=0).mean()

    # ---- printed table --------------------------------------------------
    header = f"{'model':<45} " + ''.join(f"{m:>10}" for m in methods)
    print('\n=== R^2 by method ===')
    print(header)
    for model in models:
        print(f"{model:<45} " + ''.join(f"{r2_tab[(model, m)]:>10.3f}" for m in methods))
    print('\n=== weight instability (mean bootstrap std, lower = more stable) ===')
    print(header)
    for model in models:
        print(f"{model:<45} " + ''.join(f"{instab_tab[(model, m)]:>10.3f}" for m in methods))

    # ---- figure ---------------------------------------------------------
    x = np.arange(len(models))
    width = 0.8 / len(methods)
    method_colors = {'ols': '#4c72b0', 'ridge': '#dd8452', 'pca': '#55a868'}

    fig, (ax_r2, ax_st) = plt.subplots(2, 1, figsize=(1.6 * len(models) + 4, 9))
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2) * width
        c = method_colors.get(method, None)
        ax_r2.bar(x + offset, [r2_tab[(m, method)] for m in models],
                  width, label=method, color=c)
        ax_st.bar(x + offset, [instab_tab[(m, method)] for m in models],
                  width, label=method, color=c)

    ax_r2.axhline(0, color='black', linewidth=0.8)
    ax_r2.set_ylabel('in-sample R$^2$')
    ax_r2.set_title('Fit quality (higher is better)')
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels([])
    ax_r2.legend(title='method')

    ax_st.set_ylabel('mean bootstrap std of weights')
    ax_st.set_title(f'Weight instability (lower = more stable, n_boot={n_boot})')
    ax_st.set_xticks(x)
    ax_st.set_xticklabels([pretty(m) for m in models], rotation=30, ha='right', fontsize=12)

    fig.suptitle(
        f'Method comparison ({matrix_type}, loc={loc}, norm={norm_type}, '
        f'ridge_alpha={ridge_alpha}, pca_var={pca_var})'
    )
    fig.tight_layout()
    fig.savefig('method_comparison.png', dpi=200)
    print("\nSaved figure to method_comparison.png")

    return r2_tab, instab_tab


def compute_group_importance(prop_to_prop_diff_df, model_df, fit_intercept=True,
                             normalize_target='zscore'):
    r'''
    Collective importance of each *property type* (electronic / hydrophobic /
    steric), measured as its Shapley (LMG) share of the model's R^2.

    For every subset S of the three types we fit OLS using only the features in S
    and record its R^2, phi(S). The Shapley value of type g is the average over
    all orderings of the marginal gain g brings when added to the types already
    present:

        importance(g) = sum_{S subset of types\{g}}
                          |S|! (m-|S|-1)! / m!  * ( phi(S u {g}) - phi(S) )

    with m = number of types. These values are non-negative-ish, order-independent,
    and sum *exactly* to the full-model R^2, so they form an additive decomposition
    of explained variance. Averaging over orderings shares between-type correlation
    fairly; within-type collinearity does not bias a type's R^2 (it affects the
    coefficients, not the fit).
    '''
    from itertools import permutations
    from math import factorial

    X, y = build_xy(prop_to_prop_diff_df, model_df,
                    normalize_target=normalize_target, verbose=False)

    prop_index = {p: i for i, p in enumerate(ALL_PROPS)}
    type_cols = {t: [prop_index[p] for p in PROP_TYPE_TO_PROPS[t]] for t in PROP_TYPES}

    cache = {}
    def r2_of_types(types_subset):
        key = frozenset(types_subset)
        if key in cache:
            return cache[key]
        if not types_subset:            # empty model -> predicts the mean -> R^2 = 0
            val = 0.0
        else:
            cols = [c for t in types_subset for c in type_cols[t]]
            Xs = X[:, cols]
            w, b = _fit_ols(Xs, y, fit_intercept)
            val = _r2(Xs, y, w, b)
        cache[key] = val
        return val

    groups = list(PROP_TYPES)
    m = len(groups)
    importance = {g: 0.0 for g in groups}
    for perm in permutations(groups):
        preceding = []
        prev = 0.0
        for g in perm:
            cur = r2_of_types(preceding + [g])
            importance[g] += (cur - prev)
            preceding.append(g)
            prev = cur
    for g in groups:
        importance[g] /= factorial(m)

    full_r2 = r2_of_types(groups)
    return importance, full_r2


def _stacked_type_bars(ax, models, type_to_vals, totals=None, total_fmt=None):
    '''
    Draw one stacked bar per model, one segment per property type, and write each
    segment's magnitude share (|segment| / sum of |segments|) inside it.
    Handles mixed-sign stacks as a diverging stack: positive segments stack up
    from 0, negative segments stack down from 0. For all-positive or all-negative
    stacks this reduces to an ordinary stacked bar. `totals`/`total_fmt` optionally
    annotate each stack's height (e.g. the full R^2).
    '''
    x = np.arange(len(models))
    # denominator = total magnitude per model (well-defined even for mixed signs)
    stack_abs = np.sum([np.abs(type_to_vals[t]) for t in PROP_TYPES], axis=0)

    pos_bottoms = np.zeros(len(models))
    neg_bottoms = np.zeros(len(models))
    for ptype in PROP_TYPES:
        vals = np.asarray(type_to_vals[ptype], dtype=float)
        bottom = np.where(vals >= 0, pos_bottoms, neg_bottoms)
        ax.bar(x, vals, bottom=bottom, color=PROP_TYPE_TO_COLOR[ptype], label=ptype)
        # magnitude share of the stack, written at the segment's midpoint
        for xi, v, b, denom in zip(x, vals, bottom, stack_abs):
            if denom > 1e-12 and abs(v) / denom > 0.03:   # skip labels on slivers
                ax.text(float(xi), b + v / 2.0, f'{100.0 * abs(v) / denom:.0f}%',
                        ha='center', va='center', fontsize=18, color='white',
                        fontweight='bold')
        pos_bottoms = pos_bottoms + np.where(vals >= 0, vals, 0.0)
        neg_bottoms = neg_bottoms + np.where(vals < 0, vals, 0.0)

    if totals is not None:
        for xi, tot in zip(x, totals):
            ax.text(float(xi), tot + 0.01 * stack_abs.max(),
                    total_fmt.format(tot), ha='center', va='bottom', fontsize=16)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)


def plot_group_importance(model_to_group_importance, model_to_weights_and_r2):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 18})

    ## ------------------------------------------------------------------
    ## Figure with four stacked-bar panels, per model, one segment per type:
    ##   (1) collective Shapley/LMG R^2 contribution (stack == full R^2)
    ##   (2) sum of |weights| per type
    ##   (3) sum of *positive* weights per type
    ##   (4) sum of *negative* weights per type
    ## Each segment is labelled with its % of the full stack.
    ## ------------------------------------------------------------------
    models = list(model_to_group_importance.keys())
    prop_to_type = {
        p: ptype for ptype, plist in PROP_TYPE_TO_PROPS.items() for p in plist
    }

    # (1) Shapley R^2 contributions
    r2_by_type = {
        t: np.array([model_to_group_importance[m][0][t] for m in models])
        for t in PROP_TYPES
    }
    full_r2 = np.array([model_to_group_importance[m][1] for m in models])

    # (2-5) weight-based notions: |w|, signed, positive-only, negative-only, per type
    absw_by_type = {t: np.zeros(len(models)) for t in PROP_TYPES}
    netw_by_type = {t: np.zeros(len(models)) for t in PROP_TYPES}
    for mi, m in enumerate(models):
        weights = model_to_weights_and_r2[m][0]
        for p, w in zip(ALL_PROPS, weights):
            t = prop_to_type[p]
            absw_by_type[t][mi] += abs(w)
            netw_by_type[t][mi] += w

    fig, (ax_r2, ax_w, ax_net) = plt.subplots(
        3, 1, figsize=(1.6 * len(models) + 4, 16), sharex=True
    )

    _stacked_type_bars(ax_r2, models, r2_by_type,
                       totals=full_r2, total_fmt='R$^2$={:.2f}')
    ax_r2.set_ylabel('Shapley share of R$^2$')
    ax_r2.set_title('Collective importance: Shapley $R^2$ contribution')
    ax_r2.legend(title='property type', loc='upper left', bbox_to_anchor=(1.01, 1.0))

    _stacked_type_bars(ax_w, models, absw_by_type)
    ax_w.set_ylabel(r'$\sum |w_p|$ per type')
    ax_w.set_title(r'Alternative importance: sum of $|$weights$|$ per type')

    _stacked_type_bars(ax_net, models, netw_by_type)
    ax_net.set_ylabel(r'$\sum_p w_p$ per type')
    ax_net.set_title(r'Signed sum of weights per type (collinearity-robust aggregate)')
    ax_net.set_xticklabels([pretty(m) for m in models], rotation=30, ha='right',
                           fontsize=16)

    fig.suptitle(
        f'Property-type importance '
        f'({matrix_type}, loc={loc}, norm={norm_type}, target={normalize_target})'
    )
    fig.tight_layout()
    fig.savefig('property_type_importance.png', dpi=200)
    print("Saved figure to property_type_importance.png")


if __name__ == '__main__':

    norm_type = 'zscore'
    use_abs = True
    fit_intercept = True
    method = 'ridge'          # 'ols', 'ridge', or 'pca'
    ridge_alpha = 1.0       # L2 strength (only used when method == 'ridge')
    pca_var = 0.95          # variance kept per type (only used when method == 'pca')
    normalize_target = 'zscore'   # 'zscore', 'std', or None -> makes weight scale comparable

    ## load property matrices
    prop_to_prop_diff_df = load_property_difference_matrices(norm_type=norm_type, use_abs=use_abs)

    models = ['blosum62', 'proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'neg_ddg', 'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']

    matrix_type = 'mean_pred_destab_symmetric' # 'mean_of_abs_symmetric' 'mean_pred_destab_symmetric'
    loc = 'all'

    model_to_weights_and_r2 = {}
    model_to_group_importance = {}
    for model in models:

        ## load matrix of interest
        model_df = get_model_df(model, matrix_type, loc)

        print(np.nanmin(model_df.values), np.nanmax(model_df.values))

        weights, r2 = perform_linear_regression(
            prop_to_prop_diff_df, model_df, fit_intercept=fit_intercept,
            method=method, ridge_alpha=ridge_alpha, pca_var=pca_var,
            normalize_target=normalize_target,
        )

        model_to_weights_and_r2[model] = weights, r2

        ## collective importance of each property type (Shapley/LMG share of R^2)
        model_to_group_importance[model] = compute_group_importance(
            prop_to_prop_diff_df, model_df, fit_intercept=fit_intercept,
            normalize_target=normalize_target,
        )

    plot_learned_property_weights(model_to_weights_and_r2)
    plot_group_importance(model_to_group_importance, model_to_weights_and_r2)

    # ## per-method comparison: fit quality vs. weight stability
    # compare_methods(
    #     prop_to_prop_diff_df, models, fit_intercept=fit_intercept,
    #     methods=('ols', 'ridge', 'pca'), ridge_alpha=ridge_alpha, pca_var=pca_var,
    #     normalize_target=normalize_target,
    # )


