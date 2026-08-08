'''
Is a property's association with a model matrix related to how redundant that
property is within its own type?

For every individual property p we compute

  x = how collinear p is with the OTHER properties of its own type
      - 'mean_abs_corr'   mean |corr(p, q)| over q in the same type, q != p
      - 'max_abs_corr'    max  |corr(p, q)|
      - 'within_type_R2'  R^2 of regressing p on all other properties of its type
                          (the multiple correlation; equals 1 - 1/VIF)

  y = Spearman correlation between p's own 20x20 difference matrix |x_a,p - x_b,p|
      and the model matrix (default BLOSUM62), over the 190 unordered AA pairs.
      Reported both signed (BLOSUM's are systematically negative) and as |rho|.

Collinearity is computed at two different levels, which are NOT the same object:
  'difference' : 380 off-diagonal AA pairs x 50 properties  (matches y's construction)
  'value'      : 20 amino acids x 50 properties             (what the type distances use)

Outputs one figure per level:
  collinearity_vs_<model>__<level>_level.png
'''

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from property_importance_analysis import (
    load_property_difference_matrices, get_model_df, pretty,
)
from directionality_analysis import load_standardized_property_df, IU
from aa_properties.constants import PROP_TYPES, PROP_TYPE_TO_PROPS, PROP_TYPE_TO_COLOR

N_AA = 20
ORDERED_PROPS = [p for t in PROP_TYPES for p in PROP_TYPE_TO_PROPS[t]]
PROP_TO_TYPE = {p: t for t, plist in PROP_TYPE_TO_PROPS.items() for p in plist}


# ----------------------------------------------------------------------------
# x : within-type collinearity of each individual property
# ----------------------------------------------------------------------------
def _design(level, norm_type):
    '''Feature matrix whose columns are ORDERED_PROPS.'''
    if level == 'value':
        prop_df = load_standardized_property_df(norm_type=norm_type)
        return prop_df[ORDERED_PROPS].values.astype(float)      # (20, 50)
    elif level == 'difference':
        prop_diff = load_property_difference_matrices(norm_type=norm_type)
        off = ~np.eye(N_AA, dtype=bool)
        return np.column_stack([prop_diff[p].values[off] for p in ORDERED_PROPS])
    raise ValueError(f"level must be 'value' or 'difference', got {level!r}")


def within_type_collinearity(level='difference', norm_type='zscore'):
    '''
    For each property, how redundant it is with the other members of its type.
    Returns dict measure -> {property: value}.
    '''
    X = _design(level, norm_type)
    C = np.corrcoef(X, rowvar=False)
    col_of = {p: i for i, p in enumerate(ORDERED_PROPS)}

    mean_abs, max_abs, r2 = {}, {}, {}
    for p in ORDERED_PROPS:
        peers = [q for q in PROP_TYPE_TO_PROPS[PROP_TO_TYPE[p]] if q != p]
        ip, iq = col_of[p], [col_of[q] for q in peers]

        c = np.abs(C[ip, iq])
        mean_abs[p], max_abs[p] = c.mean(), c.max()

        # multiple R^2 of p on its peers (1 - 1/VIF)
        y = X[:, ip]
        A = np.column_stack([X[:, iq], np.ones(X.shape[0])])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2[p] = 1.0 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else np.nan

    return dict(mean_abs_corr=mean_abs, max_abs_corr=max_abs, within_type_R2=r2)


# ----------------------------------------------------------------------------
# y : Spearman corr of each property's difference matrix with the model matrix
# ----------------------------------------------------------------------------
def property_vs_model_spearman(model='blosum62', matrix_type=None, loc=None,
                               norm_type='zscore'):
    prop_diff = load_property_difference_matrices(norm_type=norm_type)
    M = get_model_df(model, matrix_type, loc).values.astype(float)
    m = np.isfinite(M[IU])
    mv = M[IU][m]

    rho = {}
    for p in ORDERED_PROPS:
        d = prop_diff[p].values[IU][m]
        rho[p] = spearmanr(mv, d).correlation
    return rho


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def plot_relationship(collin, rho, level, model, norm_type, x_measures):
    plt.rcParams.update({'font.size': 15})

    y_variants = [('signed', lambda v: v, r'Spearman $\rho$(prop. diff, model)'),
                  ('abs', np.abs, r'$|$Spearman $\rho|$')]

    fig, axes = plt.subplots(len(y_variants), len(x_measures),
                             figsize=(9 * len(x_measures), 7.5 * len(y_variants)),
                             squeeze=False)

    for r, (yname, yfun, ylab) in enumerate(y_variants):
        for c, xm in enumerate(x_measures):
            ax = axes[r][c]
            xs_all, ys_all = [], []
            for t in PROP_TYPES:
                props = PROP_TYPE_TO_PROPS[t]
                xs = np.array([collin[xm][p] for p in props])
                ys = yfun(np.array([rho[p] for p in props]))
                xs_all.append(xs)
                ys_all.append(ys)
                ax.scatter(xs, ys, s=90, color=PROP_TYPE_TO_COLOR[t],
                           edgecolors='black', linewidths=0.5, label=None, zorder=3)
                # per-type trend + correlation
                if len(xs) > 2:
                    b1, b0 = np.polyfit(xs, ys, 1)
                    xx = np.array([xs.min(), xs.max()])
                    ax.plot(xx, b0 + b1 * xx, color=PROP_TYPE_TO_COLOR[t],
                            linewidth=2, alpha=0.8, zorder=2)
                rt = spearmanr(xs, ys).correlation
                ax.scatter([], [], color=PROP_TYPE_TO_COLOR[t],
                           label=rf'{t}: $\rho$={rt:+.2f}')

            X = np.concatenate(xs_all)
            Y = np.concatenate(ys_all)
            rho_all, p_all = spearmanr(X, Y)
            b1, b0 = np.polyfit(X, Y, 1)
            xx = np.array([X.min(), X.max()])
            ax.plot(xx, b0 + b1 * xx, color='black', linestyle='--',
                    linewidth=2, zorder=1)

            ax.axhline(0, color='grey', linewidth=0.8)
            ax.set_xlabel(f'within-type collinearity  ({xm})')
            ax.set_ylabel(ylab)
            ax.set_title(rf'all 50 props: Spearman $\rho$={rho_all:+.2f} (p={p_all:.3g})',
                         fontsize=16)
            ax.legend(fontsize=13, title='per type')

    fig.suptitle(f'Within-type collinearity vs association with {pretty(model)}\n'
                 f'(collinearity measured at the {level.upper()} level, norm={norm_type})',
                 fontsize=20)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = f'collinearity_vs_{model}__{level}_level.png'
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f'Saved figure to {out}')


def print_report(collin, rho, level, x_measures):
    print(f'\n===== collinearity level: {level} =====')
    for xm in x_measures:
        print(f'\n  x = {xm}')
        for t in PROP_TYPES:
            props = PROP_TYPE_TO_PROPS[t]
            xs = np.array([collin[xm][p] for p in props])
            ys = np.array([rho[p] for p in props])
            r_s, p_s = spearmanr(xs, ys)
            r_a, p_a = spearmanr(xs, np.abs(ys))
            print(f'    {t:12s} n={len(props):2d}  '
                  f'rho(x, signed) = {r_s:+.3f} (p={p_s:.3g})   '
                  f'rho(x, |rho|)  = {r_a:+.3f} (p={p_a:.3g})')
        xs = np.array([collin[xm][p] for p in ORDERED_PROPS])
        ys = np.array([rho[p] for p in ORDERED_PROPS])
        r_s, p_s = spearmanr(xs, ys)
        r_a, p_a = spearmanr(xs, np.abs(ys))
        print(f'    {"ALL":12s} n={len(ORDERED_PROPS):2d}  '
              f'rho(x, signed) = {r_s:+.3f} (p={p_s:.3g})   '
              f'rho(x, |rho|)  = {r_a:+.3f} (p={p_a:.3g})')


if __name__ == '__main__':

    model = 'blosum62'
    norm_type = 'zscore'
    matrix_type, loc = None, None      # ignored for blosum62

    rho = property_vs_model_spearman(model, matrix_type, loc, norm_type)

    # multiple-R^2 is only trustworthy where n >> #peers, i.e. the difference
    # level (380 rows). At the value level (20 amino acids vs up to 17 peers) it
    # is saturated, so we use max |corr| there instead.
    level_to_x = {
        'difference': ['mean_abs_corr', 'within_type_R2'],
        'value': ['mean_abs_corr', 'max_abs_corr'],
    }

    for level, x_measures in level_to_x.items():
        collin = within_type_collinearity(level=level, norm_type=norm_type)
        print_report(collin, rho, level, x_measures)
        plot_relationship(collin, rho, level, model, norm_type, x_measures)
