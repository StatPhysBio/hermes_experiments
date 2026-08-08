'''
Merged per-(matrix_type, loc) summary figure.

One column, nine panels sharing the x axis (models):
  1. sum of |regression weights| per property type      (stacked)
  2. signed sum of regression weights per type          (stacked)
  3. Shapley (LMG) share of R^2 per type                (stacked, total = full R^2)
  4. TYPE-LEVEL ridge weights, EUCLIDEAN distance       (grouped, R^2 annotated)
  5. TYPE-LEVEL ridge weights, MAHALANOBIS (whitened)   (grouped, R^2 annotated)
  6. marginal Spearman rho, EUCLIDEAN type distance     (grouped, Mantel stars)
  7. partial  Spearman rho, EUCLIDEAN type distance     (grouped, Mantel stars)
  8. marginal Spearman rho, MAHALANOBIS (whitened)      (grouped, Mantel stars)
  9. partial  Spearman rho, MAHALANOBIS (whitened)      (grouped, Mantel stars)

Panels 1-3 come from property_importance_analysis.py (per-property ridge
regression + Shapley decomposition). Panels 4-5 fit a ridge regression *directly
at the property-type level* (one feature per type = its distance matrix), so the
weights are read off directly with no aggregation step - see type_level_ridge().
Panels 6-9 come from directionality_analysis.py (Mantel tests).
See property_importance_methods.md and directionality_methods.md for the math.

Figures are written to ./property_importance_analysis/ with names describing the
matrix_type and loc. Analysis results are cached in
./property_importance_analysis/_cache/ so the plots can be re-rendered without
rerunning the permutation tests. Pass --recompute (or change any analysis
parameter, which invalidates the cache automatically) to force a fresh run.

Usage:
    python merged_importance_figures.py              # reuse cached analysis, replot
    python merged_importance_figures.py --recompute  # force a fresh analysis
'''

import os
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt

from property_importance_analysis import (
    get_model_df, load_property_difference_matrices, perform_linear_regression,
    compute_group_importance, _stacked_type_bars, pretty, _fit_ols, _r2,
)
from directionality_analysis import (
    load_standardized_property_df, build_type_distance_matrices,
    mantel_spearman, partial_mantel_spearman, IU, _stars,
)
from aa_properties.constants import (
    PROP_TYPES, PROP_TYPE_TO_PROPS, PROP_TYPE_TO_COLOR, ALL_PROPS,
)

OUT_DIR = 'property_importance_analysis'
CACHE_DIR = os.path.join(OUT_DIR, '_cache')

N_AA = 20

# Which cached quantities come from the fast (regression) vs slow (permutation)
# half of the analysis. If a new CHEAP key appears, get_panels recomputes only
# that part and keeps the expensive Mantel results already on disk.
CHEAP_KEYS = ('absw', 'netw', 'shap', 'full_r2', 'tw', 'tw_r2', 'tshap', 'tshap_r2')
EXPENSIVE_KEYS = ('rho', 'pval', 'prho', 'ppval')


def _grouped_type_bars(ax, models, type_to_vals, type_to_p=None,
                       totals=None, total_fmt=None):
    '''
    Grouped bars per model, one bar per property type. If `type_to_p` is given,
    significance stars are written on each bar; if `totals` is given, that value
    (e.g. R^2) is annotated above each model's group.
    '''
    x = np.arange(len(models))
    width = 0.8 / len(PROP_TYPES)
    span = max(np.max(np.abs([type_to_vals[t] for t in PROP_TYPES])), 1e-6)
    for k, ptype in enumerate(PROP_TYPES):
        offset = (k - (len(PROP_TYPES) - 1) / 2) * width
        vals = np.asarray(type_to_vals[ptype], dtype=float)
        bars = ax.bar(x + offset, vals, width, color=PROP_TYPE_TO_COLOR[ptype],
                      label=ptype)
        if type_to_p is not None:
            for b, v, pv in zip(bars, vals, type_to_p[ptype]):
                star = _stars(pv)
                if star != 'ns':
                    va = 'bottom' if v >= 0 else 'top'
                    ax.text(b.get_x() + b.get_width() / 2,
                            v + (0.02 * span if v >= 0 else -0.02 * span),
                            star, ha='center', va=va, fontsize=15, fontweight='bold')
    if totals is not None:
        group_top = np.max([np.asarray(type_to_vals[t]) for t in PROP_TYPES], axis=0)
        for xi, tot, top in zip(x, totals, group_top):
            ax.text(float(xi), max(top, 0) + 0.06 * span, total_fmt.format(tot),
                    ha='center', va='bottom', fontsize=15)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)


# backwards-compatible alias
_grouped_rho_bars = _grouped_type_bars


def type_level_ridge(model_df, type_to_dist, ridge_alpha=1.0,
                     normalize_target='zscore', fit_intercept=True):
    '''
    Ridge regression performed directly at the level of PROPERTY TYPE.

    Instead of fitting one weight per property and aggregating afterwards, the
    design matrix has exactly one column per type - the type's dissimilarity
    D_t(a, b) (Euclidean or Mahalanobis/whitened, see
    directionality_analysis.build_type_distance_matrices):

        M(a,b) ~ beta_0 + sum_t  w_t * D_t(a,b)

    Because there are only three, mutually much-less-collinear features, the
    weights are directly interpretable and need no Shapley/aggregation step.
    Both X and y are standardized, so the returned w_t are STANDARDIZED
    coefficients ("SDs of the target per SD of that type's distance") and are
    therefore comparable across types and across models.

    Returns (dict type -> weight, R^2).
    '''
    off_diag = ~np.eye(N_AA, dtype=bool)
    X = np.column_stack([type_to_dist[t][off_diag] for t in PROP_TYPES])
    y = model_df.values.astype(float)[off_diag]

    finite = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[finite], y[finite]

    if normalize_target == 'zscore':
        y = (y - y.mean()) / y.std()
    elif normalize_target == 'std':
        y = y / y.std()

    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    if fit_intercept:
        mu, ybar = X.mean(axis=0), y.mean()
    else:
        mu, ybar = np.zeros(X.shape[1]), 0.0

    Z = (X - mu) / sd                                  # standardized design
    A = Z.T @ Z + ridge_alpha * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (y - ybar))           # standardized coefficients

    y_pred = Z @ b + ybar
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    return {t: b[i] for i, t in enumerate(PROP_TYPES)}, r2


def _type_level_xy(model_df, type_to_dist, normalize_target='zscore'):
    '''Design matrix (one column per property type) and target for the
    type-level model, off-diagonal pairs only, NaN-filtered.'''
    off_diag = ~np.eye(N_AA, dtype=bool)
    X = np.column_stack([type_to_dist[t][off_diag] for t in PROP_TYPES])
    y = model_df.values.astype(float)[off_diag]

    finite = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[finite], y[finite]

    if normalize_target == 'zscore':
        y = (y - y.mean()) / y.std()
    elif normalize_target == 'std':
        y = y / y.std()
    return X, y


def type_level_shapley(model_df, type_to_dist, normalize_target='zscore',
                       fit_intercept=True):
    '''
    Shapley (LMG) decomposition of R^2 for the TYPE-LEVEL model (see
    type_level_ridge). Identical machinery to
    property_importance_analysis.compute_group_importance, except each "player"
    is a single feature (that type's distance) rather than a block of ~17
    per-property columns - so here the decomposition is an exact per-feature
    Shapley value.

    Values are non-negative-ish, order-independent, and sum exactly to the
    full three-feature model's R^2. Returns (dict type -> share, full R^2).
    '''
    from itertools import permutations
    from math import factorial

    X, y = _type_level_xy(model_df, type_to_dist, normalize_target)
    col_of = {t: i for i, t in enumerate(PROP_TYPES)}

    cache = {}
    def r2_of(types_subset):
        key = frozenset(types_subset)
        if key in cache:
            return cache[key]
        if not types_subset:                 # empty model -> predicts the mean
            val = 0.0
        else:
            Xs = X[:, [col_of[t] for t in types_subset]]
            w, b = _fit_ols(Xs, y, fit_intercept)
            val = _r2(Xs, y, w, b)
        cache[key] = val
        return val

    groups = list(PROP_TYPES)
    m = len(groups)
    importance = {g: 0.0 for g in groups}
    for perm in permutations(groups):
        preceding, prev = [], 0.0
        for g in perm:
            cur = r2_of(preceding + [g])
            importance[g] += (cur - prev)
            preceding.append(g)
            prev = cur
    for g in groups:
        importance[g] /= factorial(m)

    return importance, r2_of(groups)


def compute_regression_panels(models, matrix_type, loc, prop_diff, dist_by_metric,
                              fit_intercept=True, method='ridge', ridge_alpha=1.0,
                              pca_var=0.95, normalize_target='zscore', **_ignored):
    '''
    The CHEAP half of the analysis: per-property ridge weights, their per-type
    Shapley R^2 decomposition, and the type-level ridge weights + type-level
    Shapley. No permutation testing, so this runs in seconds and can be
    recomputed freely without touching the expensive Mantel cache.
    '''
    prop_to_type = {p: t for t, plist in PROP_TYPE_TO_PROPS.items() for p in plist}

    absw = {t: np.zeros(len(models)) for t in PROP_TYPES}
    netw = {t: np.zeros(len(models)) for t in PROP_TYPES}
    shap = {t: np.zeros(len(models)) for t in PROP_TYPES}
    full_r2 = np.zeros(len(models))
    tw = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}
    tw_r2 = {m: np.zeros(len(models)) for m in dist_by_metric}
    tshap = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}
    tshap_r2 = {m: np.zeros(len(models)) for m in dist_by_metric}

    for mi, model in enumerate(models):
        model_df = get_model_df(model, matrix_type, loc)

        # per-property ridge weights, aggregated by type
        weights, _ = perform_linear_regression(
            prop_diff, model_df, fit_intercept=fit_intercept, method=method,
            ridge_alpha=ridge_alpha, pca_var=pca_var, normalize_target=normalize_target,
        )
        for p, w in zip(ALL_PROPS, weights):
            absw[prop_to_type[p]][mi] += abs(w)
            netw[prop_to_type[p]][mi] += w

        # per-type Shapley R^2 of the 50-feature model
        imp, r2 = compute_group_importance(
            prop_diff, model_df, fit_intercept=fit_intercept,
            normalize_target=normalize_target,
        )
        for t in PROP_TYPES:
            shap[t][mi] = imp[t]
        full_r2[mi] = r2

        # type-level model: one feature per type
        for metric, type_to_dist in dist_by_metric.items():
            w_t, r2_t = type_level_ridge(
                model_df, type_to_dist, ridge_alpha=ridge_alpha,
                normalize_target=normalize_target, fit_intercept=fit_intercept,
            )
            imp_t, r2_shap_t = type_level_shapley(
                model_df, type_to_dist, normalize_target=normalize_target,
                fit_intercept=fit_intercept,
            )
            for t in PROP_TYPES:
                tw[metric][t][mi] = w_t[t]
                tshap[metric][t][mi] = imp_t[t]
            tw_r2[metric][mi] = r2_t
            tshap_r2[metric][mi] = r2_shap_t

    return dict(absw=absw, netw=netw, shap=shap, full_r2=full_r2,
                tw=tw, tw_r2=tw_r2, tshap=tshap, tshap_r2=tshap_r2)


def compute_mantel_panels(models, matrix_type, loc, dist_by_metric,
                          n_perm=1999, seed=0, **_ignored):
    '''
    The EXPENSIVE half: marginal and partial Mantel/Spearman tests, which need
    n_perm label permutations each. This is what the cache is really protecting.
    '''
    rng = np.random.default_rng(seed)
    rho = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}
    pval = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}
    prho = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}
    ppval = {m: {t: np.zeros(len(models)) for t in PROP_TYPES} for m in dist_by_metric}

    for mi, model in enumerate(models):
        M = get_model_df(model, matrix_type, loc).values.astype(float)
        mask = np.isfinite(M[IU])
        for metric, type_to_dist in dist_by_metric.items():
            for t in PROP_TYPES:
                r, p = mantel_spearman(M, type_to_dist[t], mask, n_perm, rng)
                rho[metric][t][mi] = r
                pval[metric][t][mi] = p

                others = [type_to_dist[o] for o in PROP_TYPES if o != t]
                rp, pp = partial_mantel_spearman(M, type_to_dist[t], others,
                                                 mask, n_perm, rng)
                prho[metric][t][mi] = rp
                ppval[metric][t][mi] = pp

    return dict(rho=rho, pval=pval, prho=prho, ppval=ppval)


def compute_panels(models, matrix_type, loc, prop_diff, dist_by_metric, **kwargs):
    '''Full analysis for one (matrix_type, loc): cheap + expensive halves.'''
    panels = compute_regression_panels(models, matrix_type, loc, prop_diff,
                                       dist_by_metric, **kwargs)
    panels.update(compute_mantel_panels(models, matrix_type, loc, dist_by_metric,
                                        **kwargs))
    return panels


def get_panels(models, matrix_type, loc, prop_diff, dist_by_metric,
               recompute=False, cache_dir=CACHE_DIR, **kwargs):
    '''
    Cached wrapper around compute_panels. Results are pickled per
    (matrix_type, loc) so the plotting can be re-run without redoing the
    (slow) permutation tests. The cache stores the model list and the analysis
    config; a mismatch - or recompute=True - forces a fresh computation.
    '''
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'{matrix_type}__loc_{loc}.pkl')

    config = dict(models=list(models), matrix_type=matrix_type, loc=loc, **kwargs)

    if not recompute and os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                cached = pickle.load(f)
            if cached.get('_config') == config:
                if all(k in cached for k in EXPENSIVE_KEYS):
                    missing = [k for k in CHEAP_KEYS if k not in cached]
                    if not missing:
                        print('  (loaded cached analysis)')
                        return cached
                    # a new cheap analysis was added since this cache was written:
                    # recompute only that part and keep the costly Mantel results
                    print(f'  (cache missing {missing} -> recomputing cheap part only)')
                    cached.update(compute_regression_panels(
                        models, matrix_type, loc, prop_diff, dist_by_metric, **kwargs))
                    with open(path, 'wb') as f:
                        pickle.dump(cached, f)
                    return cached
                print('  (cache missing permutation results -> recomputing)')
            else:
                print('  (cache config mismatch -> recomputing)')
        except Exception as e:                     # corrupt / stale pickle
            print(f'  (could not read cache: {e} -> recomputing)')

    panels = compute_panels(models, matrix_type, loc, prop_diff, dist_by_metric,
                            **kwargs)
    panels['_config'] = config
    with open(path, 'wb') as f:
        pickle.dump(panels, f)
    print(f'  (cached analysis -> {path})')
    return panels


def make_merged_figure(models, matrix_type, loc, panels, norm_type, normalize_target,
                       method, out_dir=OUT_DIR):
    plt.rcParams.update({
        'font.size': 20,
        'axes.labelsize': 24,      # y labels
        'axes.titlesize': 22,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 19,
    })

    fig, axes = plt.subplots(11, 1, figsize=(2.2 * len(models) + 6, 60), sharex=True)
    (ax_w, ax_net, ax_shap, ax_tw_eu, ax_ts_eu, ax_tw_mh, ax_ts_mh,
     ax_eu, ax_eu_p, ax_mh, ax_mh_p) = axes

    _stacked_type_bars(ax_w, models, panels['absw'])
    ax_w.set_ylabel(r'$\sum |w_p|$')
    ax_w.set_title(r'Linear-regression weights: sum of $|$weights$|$ per type')
    ax_w.legend(title='property type', loc='upper left', bbox_to_anchor=(1.01, 1.0))

    _stacked_type_bars(ax_net, models, panels['netw'])
    ax_net.set_ylabel(r'$\sum_p w_p$')
    ax_net.set_title(r'Linear-regression weights: signed sum per type')

    _stacked_type_bars(ax_shap, models, panels['shap'],
                       totals=panels['full_r2'], total_fmt='R$^2$={:.2f}')
    ax_shap.set_ylabel(r'Shapley share of $R^2$')
    ax_shap.set_title(r'Collective importance: Shapley $R^2$ contribution')

    _grouped_type_bars(ax_tw_eu, models, panels['tw']['euclidean'],
                       totals=panels['tw_r2']['euclidean'], total_fmt='R$^2$={:.2f}')
    ax_tw_eu.set_ylabel(r'$w_t$ (std.)')
    ax_tw_eu.set_title(r'Type-level ridge weights (Euclidean type distance)')

    _stacked_type_bars(ax_ts_eu, models, panels['tshap']['euclidean'],
                       totals=panels['tshap_r2']['euclidean'], total_fmt='R$^2$={:.2f}')
    ax_ts_eu.set_ylabel(r'Shapley share of $R^2$')
    ax_ts_eu.set_title(r'Type-level Shapley $R^2$ contribution (Euclidean type distance)')

    _grouped_type_bars(ax_tw_mh, models, panels['tw']['mahalanobis'],
                       totals=panels['tw_r2']['mahalanobis'], total_fmt='R$^2$={:.2f}')
    ax_tw_mh.set_ylabel(r'$w_t$ (std.)')
    ax_tw_mh.set_title(r'Type-level ridge weights (Mahalanobis / whitened)')

    _stacked_type_bars(ax_ts_mh, models, panels['tshap']['mahalanobis'],
                       totals=panels['tshap_r2']['mahalanobis'], total_fmt='R$^2$={:.2f}')
    ax_ts_mh.set_ylabel(r'Shapley share of $R^2$')
    ax_ts_mh.set_title(r'Type-level Shapley $R^2$ contribution (Mahalanobis / whitened)')

    _grouped_rho_bars(ax_eu, models, panels['rho']['euclidean'],
                      panels['pval']['euclidean'])
    ax_eu.set_ylabel(r'Spearman $\rho$')
    ax_eu.set_title(r'Directionality: MARGINAL Spearman $\rho$ (Euclidean distance)')

    _grouped_rho_bars(ax_eu_p, models, panels['prho']['euclidean'],
                      panels['ppval']['euclidean'])
    ax_eu_p.set_ylabel(r'partial $\rho$')
    ax_eu_p.set_title(r'Directionality: PARTIAL Spearman $\rho$ (Euclidean distance)')

    _grouped_rho_bars(ax_mh, models, panels['rho']['mahalanobis'],
                      panels['pval']['mahalanobis'])
    ax_mh.set_ylabel(r'Spearman $\rho$')
    ax_mh.set_title(r'Directionality: MARGINAL Spearman $\rho$ (Mahalanobis / whitened)')

    _grouped_rho_bars(ax_mh_p, models, panels['prho']['mahalanobis'],
                      panels['ppval']['mahalanobis'])
    ax_mh_p.set_ylabel(r'partial $\rho$')
    ax_mh_p.set_title(r'Directionality: PARTIAL Spearman $\rho$ (Mahalanobis / whitened)')
    ax_mh_p.set_xticklabels([pretty(m) for m in models], rotation=30, ha='right',
                            fontsize=20)

    fig.suptitle(f'Property-type importance & directionality — '
                 f'{matrix_type}, loc={loc}\n'
                 f'(norm={norm_type}, target={normalize_target}, method={method})',
                 fontsize=24)
    fig.tight_layout(rect=[0, 0, 1, 0.975])

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{matrix_type}__loc_{loc}.png')
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"  -> saved {out_path}")


def plot_rho_vs_weight(models, panels_by_combo, include_models=None, combos=None,
                       out_name='rho_vs_typeweight.png', title_suffix='',
                       out_dir=OUT_DIR):
    '''
    Scatter: type-level ridge WEIGHT (x) vs directionality Spearman rho (y),
    one point per (model, property type, matrix_type, loc), colored by type.
    2 rows (marginal / partial rho) x 2 cols (Euclidean / Mahalanobis distance).
    Both quantities are computed with the *same* distance metric in each column.

    include_models : subset of `models` to plot (default all).
    combos         : subset of panels_by_combo keys, i.e. (matrix_type, loc)
                     tuples, to pool over (default all).
    '''
    from scipy.stats import spearmanr
    plt.rcParams.update({'font.size': 15})

    include_models = include_models if include_models is not None else models
    idx = [models.index(m) for m in include_models]
    combos = combos if combos is not None else list(panels_by_combo.keys())

    fig, axes = plt.subplots(2, 2, figsize=(17, 15), squeeze=False)
    rows = [('rho', 'MARGINAL'), ('prho', 'PARTIAL')]
    metrics = ['euclidean', 'mahalanobis']

    for r, (rho_key, rho_lab) in enumerate(rows):
        for c, metric in enumerate(metrics):
            ax = axes[r][c]
            per_type_xy = {t: ([], []) for t in PROP_TYPES}
            for key in combos:
                panels = panels_by_combo[key]
                for t in PROP_TYPES:
                    per_type_xy[t][0].extend(np.asarray(panels['tw'][metric][t])[idx])
                    per_type_xy[t][1].extend(np.asarray(panels[rho_key][metric][t])[idx])

            xs_all, ys_all = [], []
            for t in PROP_TYPES:
                xs = np.asarray(per_type_xy[t][0])
                ys = np.asarray(per_type_xy[t][1])
                xs_all.append(xs); ys_all.append(ys)
                rt = spearmanr(xs, ys).correlation if len(xs) > 2 else np.nan
                ax.scatter(xs, ys, s=45, color=PROP_TYPE_TO_COLOR[t],
                           edgecolors='black', linewidths=0.3, alpha=0.8,
                           label=rf'{t}: $\rho$={rt:+.2f}')

            X = np.concatenate(xs_all); Y = np.concatenate(ys_all)
            r_all, p_all = spearmanr(X, Y)
            b1, b0 = np.polyfit(X, Y, 1)
            xx = np.array([X.min(), X.max()])
            ax.plot(xx, b0 + b1 * xx, 'k--', linewidth=1.5)

            ax.axhline(0, color='grey', linewidth=0.8)
            ax.axvline(0, color='grey', linewidth=0.8)
            ax.set_xlabel(r'type-level ridge weight $w_t$ (std.)')
            ax.set_ylabel(rf'{rho_lab.lower()} Spearman $\rho$')
            ax.set_title(rf'{rho_lab} $\rho$ vs weight ({metric})'
                         '\n'
                         rf'all points: $\rho$={r_all:+.2f} (p={p_all:.2g})', fontsize=15)
            ax.legend(fontsize=12, title='per type')

    fig.suptitle('Directionality (Spearman $\\rho$) vs type-level ridge weight'
                 + (('\n' + title_suffix) if title_suffix else
                    '\npooled over all models x property types x (matrix_type, loc)'),
                 fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(out_dir, out_name)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"  -> saved {out}")


def per_property_weight_rho_correlation(models, matrix_types, locs, prop_diff,
                                        fit_intercept=True, method='ridge',
                                        ridge_alpha=1.0, pca_var=0.95,
                                        normalize_target='zscore',
                                        out_dir=OUT_DIR):
    '''
    For each individual (model, matrix_type, loc), correlate ACROSS THE 50
    INDIVIDUAL PROPERTIES:
        x_p = the property's ridge weight w_p
        y_p = Spearman rho between property p's difference matrix |x_a,p - x_b,p|
              and the model matrix (same 190 unordered off-diagonal pairs)
    Reports both Pearson and Spearman of (x_p, y_p), signed and vs |y_p|.
    Writes a CSV and returns the table as a list of dict rows.
    '''
    import csv
    from scipy.stats import pearsonr, spearmanr

    off = ~np.eye(N_AA, dtype=bool)
    # per-property difference vectors over off-diagonal pairs (model-independent)
    diff_off = {p: prop_diff[p].values[off] for p in ALL_PROPS}
    diff_iu = {p: prop_diff[p].values[IU] for p in ALL_PROPS}

    rows = []
    for matrix_type in matrix_types:
        for loc in locs:
            for model in models:
                model_df = get_model_df(model, matrix_type, loc)

                weights, _ = perform_linear_regression(
                    prop_diff, model_df, fit_intercept=fit_intercept, method=method,
                    ridge_alpha=ridge_alpha, pca_var=pca_var,
                    normalize_target=normalize_target,
                )
                w = np.asarray(weights)

                M = model_df.values.astype(float)
                mask = np.isfinite(M[IU])
                mv = M[IU][mask]
                rho_p = np.array([spearmanr(mv, diff_iu[p][mask]).correlation
                                  for p in ALL_PROPS])

                rows.append(dict(
                    model=model, matrix_type=matrix_type, loc=loc, n_props=len(ALL_PROPS),
                    pearson=pearsonr(w, rho_p)[0],
                    spearman=spearmanr(w, rho_p).correlation,
                    pearson_absrho=pearsonr(w, np.abs(rho_p))[0],
                    spearman_absrho=spearmanr(w, np.abs(rho_p)).correlation,
                ))

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'per_property_weight_rho_correlation.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> saved {csv_path}")

    # printed summary
    print(f"\n{'model':<46}{'matrix_type':<28}{'loc':<9}"
          f"{'pear':>7}{'spear':>7}{'|sp|':>7}")
    for r in rows:
        print(f"{pretty(r['model'])[:44]:<46}{r['matrix_type']:<28}{r['loc']:<9}"
              f"{r['pearson']:>7.3f}{r['spearman']:>7.3f}{r['spearman_absrho']:>7.3f}")
    allsp = np.array([r['spearman'] for r in rows], dtype=float)
    n_valid = int(np.sum(np.isfinite(allsp)))
    print(f"\n  across {n_valid}/{len(rows)} valid (model,matrix_type,loc) cases: "
          f"mean signed Spearman(w_p, rho_p) = {np.nanmean(allsp):.3f} "
          f"[{np.nanmin(allsp):.3f}, {np.nanmax(allsp):.3f}]")
    n_nan = len(rows) - n_valid
    if n_nan:
        bad = [f"{r['model']}/{r['matrix_type']}/{r['loc']}"
               for r in rows if not np.isfinite(r['spearman'])]
        print(f"  ({n_nan} NaN case(s), too few finite pairs: {', '.join(bad)})")
    return rows


def plot_netw_vs_typeweight(models, panels_by_combo, include_models=None,
                            combos=None, out_name='netw_vs_typeweight.png',
                            title_suffix='', out_dir=OUT_DIR):
    '''
    Scatter: signed SUM over a type of the individual-property ridge weights
    (x = netw[t] = sum_{p in t} w_p, from the 50-feature regression) vs the
    TYPE-LEVEL ridge weight (y = w_t, from the 3-feature regression). One point
    per (model, property type, matrix_type, loc), colored by type; two panels for
    the two distance metrics used to build the type-level features.
    '''
    from scipy.stats import spearmanr
    plt.rcParams.update({'font.size': 15})

    include_models = include_models if include_models is not None else models
    idx = [models.index(m) for m in include_models]
    combos = combos if combos is not None else list(panels_by_combo.keys())

    fig, axes = plt.subplots(1, 2, figsize=(17, 8), squeeze=False)
    for c, metric in enumerate(['euclidean', 'mahalanobis']):
        ax = axes[0][c]
        xs_all, ys_all = [], []
        for t in PROP_TYPES:
            xs, ys = [], []
            for key in combos:
                panels = panels_by_combo[key]
                xs.extend(np.asarray(panels['netw'][t])[idx])
                ys.extend(np.asarray(panels['tw'][metric][t])[idx])
            xs, ys = np.asarray(xs), np.asarray(ys)
            xs_all.append(xs); ys_all.append(ys)
            rt = spearmanr(xs, ys).correlation if len(xs) > 2 else np.nan
            ax.scatter(xs, ys, s=45, color=PROP_TYPE_TO_COLOR[t],
                       edgecolors='black', linewidths=0.3, alpha=0.8,
                       label=rf'{t}: $\rho$={rt:+.2f}')

        X = np.concatenate(xs_all); Y = np.concatenate(ys_all)
        r_all, p_all = spearmanr(X, Y)
        b1, b0 = np.polyfit(X, Y, 1)
        xx = np.array([X.min(), X.max()])
        ax.plot(xx, b0 + b1 * xx, 'k--', linewidth=1.5)
        ax.axhline(0, color='grey', linewidth=0.8)
        ax.axvline(0, color='grey', linewidth=0.8)
        ax.set_xlabel(r'per-property regression: $\sum_{p\in t} w_p$')
        ax.set_ylabel(r'type-level regression weight $w_t$ (std.)')
        ax.set_title(rf'type-level weight ({metric}) vs per-property signed sum'
                     '\n'
                     rf'all points: $\rho$={r_all:+.2f} (p={p_all:.2g})', fontsize=15)
        ax.legend(fontsize=12, title='per type')

    fig.suptitle('Type-level ridge weight  vs  signed sum of per-property weights'
                 + (('\n' + title_suffix) if title_suffix else
                    '\npooled over all models x property types x (matrix_type, loc)'),
                 fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = os.path.join(out_dir, out_name)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"  -> saved {out}")


def plot_per_property_correlation_heatmap(rows, models, matrix_types, locs,
                                          metric='spearman', out_dir=OUT_DIR):
    '''
    Heatmap of the per-property correlation between ridge weight w_p and the
    property's Spearman rho vs the model matrix: rows = models, columns =
    (matrix_type, loc), one cell per (model, matrix_type, loc) case.
    '''
    plt.rcParams.update({'font.size': 12})
    lut = {(r['model'], r['matrix_type'], r['loc']): r[metric] for r in rows}

    cols = [(mt, lc) for mt in matrix_types for lc in locs]
    A = np.full((len(models), len(cols)), np.nan)
    for i, m in enumerate(models):
        for j, (mt, lc) in enumerate(cols):
            A[i, j] = lut.get((m, mt, lc), np.nan)

    vmax = np.nanmax(np.abs(A))
    fig, ax = plt.subplots(figsize=(1.05 * len(cols) + 5, 0.6 * len(models) + 3))
    im = ax.imshow(A, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')

    for i in range(len(models)):
        for j in range(len(cols)):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center', fontsize=11,
                        color='white' if abs(A[i, j]) > 0.6 * vmax else 'black')
            else:
                ax.text(j, i, 'n/a', ha='center', va='center', fontsize=9, color='grey')

    # matrix_type group separators
    for g in range(1, len(matrix_types)):
        ax.axvline(g * len(locs) - 0.5, color='black', linewidth=2.5)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([lc for (_, lc) in cols], fontsize=12)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([pretty(m) for m in models], fontsize=12)

    # matrix_type labels above their loc groups
    for g, mt in enumerate(matrix_types):
        ax.text(g * len(locs) + (len(locs) - 1) / 2, -0.9, mt,
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f'{metric} corr( $w_p$ , $\\rho_p$ ) over 50 properties')
    ax.set_title('Per-property weight vs directionality correlation\n'
                 '(one cell per model x matrix_type x loc)', fontsize=14, pad=28)
    fig.tight_layout()
    out = os.path.join(out_dir, f'per_property_weight_rho_heatmap_{metric}.png')
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"  -> saved {out}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Merged property-type importance & directionality figures.')
    parser.add_argument(
        '--recompute', action='store_true',
        help='Redo the (slow) analysis instead of reusing the cached results in '
             'property_importance_analysis/_cache/. The cache is invalidated '
             'automatically anyway if the model list or any analysis parameter changes, '
             'so this is only needed to force a fresh run.')
    args = parser.parse_args()

    norm_type = 'zscore'
    normalize_target = 'zscore'
    fit_intercept = True
    method = 'ridge'
    ridge_alpha = 1.0
    pca_var = 0.95
    n_perm = 1999

    matrix_types = ['mean_of_abs_symmetric', 'mean_pred_stab_symmetric',
                    'mean_pred_destab_symmetric']
    locs = ['all', 'core', 'surface']

    models = ['blosum62', 'proteinmpnn_v_48_030', 'hermes_py_050',
              'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
              'neg_ddg',
              'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
              'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']

    # property-derived inputs do not depend on matrix_type / loc -> compute once
    prop_diff = load_property_difference_matrices(norm_type=norm_type)
    prop_df = load_standardized_property_df(norm_type=norm_type)
    dist_by_metric = {
        metric: build_type_distance_matrices(prop_df, distance=metric, pca_var=pca_var)
        for metric in ('euclidean', 'mahalanobis')
    }

    panels_by_combo = {}
    for matrix_type in matrix_types:
        for loc in locs:
            print(f"\n===== {matrix_type} / loc={loc} =====")
            panels = get_panels(
                models, matrix_type, loc, prop_diff, dist_by_metric,
                recompute=args.recompute,
                fit_intercept=fit_intercept, method=method, ridge_alpha=ridge_alpha,
                pca_var=pca_var, normalize_target=normalize_target, n_perm=n_perm,
            )
            panels_by_combo[(matrix_type, loc)] = panels
            make_merged_figure(models, matrix_type, loc, panels, norm_type,
                               normalize_target, method)

    # pooled scatter: directionality rho vs type-level ridge weight
    print("\n===== rho vs type-level weight (pooled) =====")
    plot_rho_vs_weight(models, panels_by_combo)

    # pooled scatter: type-level weight vs signed sum of per-property weights
    print("\n===== type-level weight vs per-property signed sum (pooled) =====")
    plot_netw_vs_typeweight(models, panels_by_combo)

    # same, single combo, excluding BLOSUM62
    print("\n===== type-level weight vs per-property signed sum (destab / all, no BLOSUM62) =====")
    plot_netw_vs_typeweight(
        models, panels_by_combo,
        include_models=[m for m in models if m != 'blosum62'],
        combos=[('mean_pred_destab_symmetric', 'all')],
        out_name='netw_vs_typeweight__destab_all_noblosum.png',
        title_suffix='mean_pred_destab_symmetric, loc=all (BLOSUM62 excluded)',
    )

    # same scatter, single combo, excluding BLOSUM62
    print("\n===== rho vs type-level weight (destab / all, no BLOSUM62) =====")
    plot_rho_vs_weight(
        models, panels_by_combo,
        include_models=[m for m in models if m != 'blosum62'],
        combos=[('mean_pred_destab_symmetric', 'all')],
        out_name='rho_vs_typeweight__destab_all_noblosum.png',
        title_suffix='mean_pred_destab_symmetric, loc=all (BLOSUM62 excluded)',
    )

    # per-INDIVIDUAL-property correlation between weight and Spearman rho,
    # for every (model, matrix_type, loc)
    print("\n===== per-property weight vs rho correlations =====")
    pp_rows = per_property_weight_rho_correlation(
        models, matrix_types, locs, prop_diff,
        fit_intercept=fit_intercept, method=method, ridge_alpha=ridge_alpha,
        pca_var=pca_var, normalize_target=normalize_target,
    )
    for metric in ('spearman', 'spearman_absrho'):
        plot_per_property_correlation_heatmap(pp_rows, models, matrix_types, locs,
                                              metric=metric)
