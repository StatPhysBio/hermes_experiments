'''
Directional question: does a HIGHER model-matrix entry correspond to an INCREASE
in a given property value?

Because the model matrices mean_pred_destab / mean_pred_stab are NOT symmetric,
we can ask this directionally. For property p define the SIGNED difference matrix

    D_p[i, j] = x_p(col j) - x_p(row i)          (perfectly antisymmetric)

and correlate it, over the 380 ordered off-diagonal amino-acid pairs, with the
model matrix M[i, j] (row i, col j). Because D_p is antisymmetric, the symmetric
part of M contributes zero, so the correlation isolates the DIRECTIONAL component
of M. A positive correlation => higher M[i, j] goes with the column residue
having a higher property value than the row residue (i.e. substituting toward
higher p raises the matrix entry).

Sign conventions:
  * destab entries are all negative; we FLIP their sign (M -> -M) so that a
    "higher entry" means the same direction of effect for both matrix types.
  * D_p uses raw property values; Spearman is scale-invariant anyway.

Significance: a Mantel permutation test (relabel amino acids) accounts for the
non-independence of pairs sharing an amino acid.

Only properties V17, V22, V44 are considered.

Output:
  signed_directionality_summary.png   Spearman rho per (property, model, matrix)
'''

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr, pearsonr

from property_importance_analysis import get_model_df, AMINOACIDS, pretty

PROPERTIES = ['V17', 'V22', 'V45']
PROP_LABEL = {                       # short human labels (edit if desired)
    'V17': 'V17',
    'V22': 'V22',
    'V45': 'V45',
}

# each condition is a (matrix_type, loc) pair, shown as its own bar
CONDITIONS = [
    # ('mean_pred_destab', 'all'),
    # ('mean_pred_stab', 'all'),
    # ('mean_pred_destab', 'core'),
    # ('mean_pred_destab', 'surface'),
    ('mean_all', 'all'),
    # ('mean_all', 'core'),
    # ('mean_all', 'surface'),
]
FLIP_SIGN = {'mean_pred_destab': True, 'mean_pred_stab': False, 'mean_all': False}
COND_COLOR = {
    ('mean_pred_destab', 'all'): '#c44e52',       # red
    ('mean_pred_stab', 'all'): '#4c72b0',         # blue
    ('mean_pred_destab', 'core'): '#8172b3',      # purple  (core)
    ('mean_pred_destab', 'surface'): '#55a868',   # green   (surface)
}


def cond_label(cond):
    mt, loc = cond
    short = mt.replace('mean_pred_', '')
    flip = ' (sign-flipped)' if FLIP_SIGN[mt] else ''
    return f'{short} / {loc}{flip}'

N_AA = len(AMINOACIDS)
OFF = ~np.eye(N_AA, dtype=bool)      # ordered off-diagonal pairs (380)


# ----------------------------------------------------------------------------
def signed_property_diff(prop, prop_df, use_abs=False):
    '''
    D[i, j] = value(col aa j) - value(row aa i), in AMINOACIDS order.
    use_abs=True returns |value(j) - value(i)|, which is SYMMETRIC (so it probes
    the magnitude of the difference, not its direction).
    '''
    vals = {aa: prop_df.loc[aa, prop] for aa in AMINOACIDS}
    v = np.array([vals[aa] for aa in AMINOACIDS], dtype=float)
    D = v[None, :] - v[:, None]      # (i,j) -> v[j] - v[i]
    return np.abs(D) if use_abs else D


def _pearson(u, v):
    u = u - u.mean(); v = v - v.mean()
    d = np.sqrt((u @ u) * (v @ v))
    return (u @ v) / d if d > 0 else np.nan


def mantel(M, D, n_perm, rng, method='spearman'):
    '''
    Correlation (spearman or pearson) between M and D over the ordered off-diagonal
    pairs, with a two-sided permutation p-value from relabelling amino acids in M
    (rows+cols jointly). The finite mask is recomputed for every permutation, so
    matrices with NaN off-diagonal entries are handled correctly (the NaN pattern
    moves with the relabelling). D is always fully finite (property differences).
    '''
    d_full = D[OFF]

    def corr(m_vals):
        finite = np.isfinite(m_vals)
        a, b = m_vals[finite], d_full[finite]
        if a.size < 3:
            return np.nan
        if method == 'spearman':
            a, b = rankdata(a), rankdata(b)
        return _pearson(a, b)

    r_obs = corr(M[OFF])
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(N_AA)
        rp = corr(M[np.ix_(perm, perm)][OFF])
        if np.isfinite(rp) and abs(rp) >= abs(r_obs) - 1e-12:
            count += 1
    return r_obs, (count + 1) / (n_perm + 1)


FDR_ALPHA = 0.05                      # BH false-discovery-rate level


def benjamini_hochberg(pvals):
    '''
    Benjamini-Hochberg FDR-adjusted p-values (q-values) for one family of tests.
    Returns an array of the same shape as `pvals`. NaN p-values are passed
    through as NaN and excluded from the family size m.
    '''
    p = np.asarray(pvals, dtype=float)
    flat = p.ravel()
    q = np.full(flat.shape, np.nan)

    finite = np.isfinite(flat)
    pf = flat[finite]
    m = pf.size
    if m == 0:
        return q.reshape(p.shape)

    order = np.argsort(pf)
    adj = pf[order] * m / np.arange(1, m + 1)      # p_(i) * m / i
    adj = np.minimum.accumulate(adj[::-1])[::-1]   # enforce monotonicity (step-up)
    qf = np.empty(m)
    qf[order] = np.clip(adj, 0, 1)
    q[finite] = qf
    return q.reshape(p.shape)


def _bh_family(p_by_key):
    '''
    Apply BH across the pooled family of every cell in one figure.
    `p_by_key` maps an arbitrary key -> array of p-values; returns the same
    mapping with q-values, preserving each array's shape.
    '''
    keys = list(p_by_key)
    arrays = [np.asarray(p_by_key[k], dtype=float) for k in keys]
    q_flat = benjamini_hochberg(np.concatenate([a.ravel() for a in arrays]))
    out, i = {}, 0
    for k, a in zip(keys, arrays):
        out[k] = q_flat[i:i + a.size].reshape(a.shape)
        i += a.size
    return out


def _stars(q, alpha=FDR_ALPHA):
    '''Single significance marker from a BH-adjusted q-value.'''
    return '*' if (np.isfinite(q) and q < alpha) else 'ns'


# ----------------------------------------------------------------------------
def analyze(models, n_perm=4999, seed=0, use_abs=False):
    prop_df = pd.read_csv('../aa_properties/aminoacid_properties.csv', index_col='abbr')
    D = {p: signed_property_diff(p, prop_df, use_abs=use_abs) for p in PROPERTIES}
    rng = np.random.default_rng(seed)

    # results[prop][condition][model] -> dict(rho, p, pearson, pearson_p)
    results = {p: {cond: {} for cond in CONDITIONS} for p in PROPERTIES}
    for cond in CONDITIONS:
        mt, loc = cond
        for model in models:
            M = get_model_df(model, mt, loc).values.astype(float)
            if FLIP_SIGN[mt]:
                M = -M
            for p in PROPERTIES:
                rho, pval = mantel(M, D[p], n_perm, rng, 'spearman')
                pear, pear_p = mantel(M, D[p], n_perm, rng, 'pearson')
                results[p][cond][model] = dict(rho=rho, p=pval,
                                               pearson=pear, pearson_p=pear_p)
    return results


def print_report(results, models):
    # BH across the whole reported family (properties x conditions x models)
    q_of = _bh_family({(p, c): np.array([results[p][c][m]['p'] for m in models])
                       for p in PROPERTIES for c in CONDITIONS})
    for p in PROPERTIES:
        print(f'\n=== property {p} ({PROP_LABEL[p]}) — signed Spearman rho(M, D_{p});'
              f' q = BH-FDR over {len(PROPERTIES) * len(CONDITIONS) * len(models)} tests ===')
        header = ''.join(f"{mt.replace('mean_pred_', '') + '/' + loc:>26}"
                         for (mt, loc) in CONDITIONS)
        print(f"{'model':<46}" + header)
        for mi, model in enumerate(models):
            row = f'{pretty(model)[:44]:<46}'
            for cond in CONDITIONS:
                r = results[p][cond][model]
                q = q_of[(p, cond)][mi]
                row += f"{r['rho']:>+9.3f} q={q:<7.4f}{_stars(q):<5}"
            print(row)


def plot_summary(results, models, n_perm, use_abs=False):
    plt.rcParams.update({'font.size': 16})
    x = np.arange(len(models))
    width = 0.8 / len(CONDITIONS)

    fig, axes = plt.subplots(len(PROPERTIES), 1,
                             figsize=(2.4 * len(models) + 5, 5.6 * len(PROPERTIES)),
                             sharex=True)
    axes = np.atleast_1d(axes)

    # Benjamini-Hochberg FDR across every bar shown in this figure
    q_of = _bh_family({(p, c): np.array([results[p][c][m]['p'] for m in models])
                       for p in PROPERTIES for c in CONDITIONS})

    for ax, p in zip(axes, PROPERTIES):
        span = max(max(abs(results[p][c][m]['rho'])
                       for m in models for c in CONDITIONS), 1e-6)
        for k, cond in enumerate(CONDITIONS):
            offset = (k - (len(CONDITIONS) - 1) / 2) * width
            vals = [results[p][cond][m]['rho'] for m in models]
            ps = q_of[(p, cond)]
            bars = ax.bar(x + offset, vals, width, color=COND_COLOR[cond],
                          label=cond_label(cond))
            for b, v, pv in zip(bars, vals, ps):
                s = _stars(pv)
                if s != 'ns':
                    ax.text(b.get_x() + b.get_width() / 2,
                            v + (0.03 * span if v >= 0 else -0.03 * span),
                            s, ha='center', va='bottom' if v >= 0 else 'top',
                            fontsize=12, fontweight='bold')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylabel((r'$|$abs$|$ ' if use_abs else 'signed ') + r'Spearman $\rho$')
        ax.set_title(f'{p}  ({PROP_LABEL[p]})', fontsize=17)
        ax.legend(title='matrix / location  (higher entry = more favorable)',
                  fontsize=12, ncol=2)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([pretty(m) for m in models], rotation=30, ha='right',
                             fontsize=14)

    if use_abs:
        title = ('Does a higher model-matrix entry correspond to a LARGER MAGNITUDE '
                 'of property difference?\n'
                 r'$\rho$ between $M[i,j]$ and $|D_p[i,j]|=|x_p(j)-x_p(i)|$  '
                 '(symmetric -> non-directional)'
                 f'  (Mantel n_perm={n_perm}; destab sign-flipped)')
        out = 'signed_directionality_summary_abs.png'
    else:
        title = ('Does a higher model-matrix entry correspond to an INCREASE in the property?\n'
                 r'signed $\rho$ between $M[i,j]$ and $D_p[i,j]=x_p(j)-x_p(i)$'
                 f'  (Mantel n_perm={n_perm}; destab sign-flipped; '
                 'compare destab core vs surface)')
        out = 'signed_directionality_summary.png'
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f'\nSaved figure to {out}')


HEATMAP_PROPS = ['V14', 'V22']
COL_LABELS = [r'$|\Delta^{prop}|$', r'$\Delta^{prop}$']        # column 0 = |Δ| magnitude, 1 = Δ signed
PROP_TO_COL_LABELS = {
    'V14': [r'$|D^{\mathrm{size}}|$', r'$D^{\mathrm{size}}$'],
    'V22': [r'$|D^{\mathrm{hydro}}|$', r'$D^{\mathrm{hydro}}$'],    
}


def _model_separators(models):
    '''Positions (between rows i and i+1 -> i+0.5) for separator lines: after the
    BLOSUM62 baseline, before neg_ddg, and after neg_ddg.'''
    seps = []
    if models and models[0] == 'blosum62':
        seps.append((0.5, 3.0))                  # (position, linewidth)
    if 'neg_ddg' in models:
        seps.append((models.index('neg_ddg') - 0.5, 2.0))
        seps.append((models.index('neg_ddg') + 0.5, 2.0))
    return seps


def _annotate(ax, r, p, cx, cy, vmax, fs=13, show_ns=False):
    col = 'white' if abs(r) > 0.6 * vmax else 'black'
    ax.text(cx, cy - 0.16, f'{r:.2f}', ha='center', va='center', fontsize=fs, color=col)
    s = _stars(p)
    if s != 'ns':
        ax.text(cx, cy + 0.22, s, ha='center', va='center',
                fontsize=fs, fontweight='bold', color=col)
    elif show_ns:
        ax.text(cx, cy + 0.22, 'ns', ha='center', va='center',
                fontsize=max(fs - 4, 8), color=col)


def _plot_heat(cond, models, r_val, p_val, vmax, transpose, out_dir):
    mt, loc = cond
    props = HEATMAP_PROPS
    flip = ' (sign-flipped)' if FLIP_SIGN[mt] else ''
    title_main = f'{mt.replace("mean_pred_", "")} / {loc}{flip}  —  Spearman r'
    note = (r'$\Delta=x(j)-x(i)$ signed;  $|\Delta|$ magnitude;  diagonal excluded;  '
            f'Mantel test, BH-FDR across figure (* q<{FDR_ALPHA:g})')
    plt.rcParams.update({'font.size': 14})

    # drop the BLOSUM62 baseline row
    keep = [i for i, m in enumerate(models) if m != 'blosum62']
    models = [models[i] for i in keep]
    r_val = {p: r_val[p][keep] for p in props}
    p_val = {p: p_val[p][keep] for p in props}

    # Benjamini-Hochberg FDR across every cell shown in this figure
    p_val = _bh_family({p: p_val[p] for p in props})

    CELL_FS = 16                                 # font size inside each cell

    if not transpose:
        # rows = models, cols = [|Δ|, Δ]; one subplot per property (shared y)
        fig, axes = plt.subplots(1, len(props), figsize=(6.5, 0.5 * len(models) + 1.8),
                                 sharey=True)
        for ax, p in zip(axes, props):
            A, P = r_val[p], p_val[p]
            im = ax.imshow(A, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    _annotate(ax, A[i, j], P[i, j], j, i, vmax, fs=CELL_FS, show_ns=True)
            ax.set_xticks([0, 1]); ax.set_xticklabels(PROP_TO_COL_LABELS[p], fontsize=18)
            ax.set_title(p, fontsize=17)
            ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=1.5)
            for pos, lw in _model_separators(models):
                ax.axhline(pos, color='black', linewidth=lw)
        axes[0].set_yticks(range(len(models)))
        axes[0].set_yticklabels([pretty(m) for m in models], fontsize=16)
        cb = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.03)
        cb.set_label('Spearman r', fontsize=18)
        cb.ax.tick_params(labelsize=15)
        out = f'heatmap_spearman__{mt.replace("mean_pred_", "")}_{loc}.png'
    else:
        # transposed: rows = [|Δ|, Δ], cols = models; one subplot per property (shared x)
        fig, axes = plt.subplots(len(props), 1,
                                 figsize=(0.7 * len(models) + 2.5, 1.15 * len(props) + 1.2),
                                 sharex=True)
        for ax, p in zip(axes, props):
            A, P = r_val[p].T, p_val[p].T            # (2, n_models)
            im = ax.imshow(A, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    _annotate(ax, A[i, j], P[i, j], j, i, vmax, fs=CELL_FS, show_ns=True)
            ax.set_yticks([0, 1]); ax.set_yticklabels(PROP_TO_COL_LABELS[p], fontsize=17)
            ax.set_ylabel(p, fontsize=17)
            ax.set_xticks(np.arange(-.5, len(models), 1), minor=True)
            ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=1.5)
            for pos, lw in _model_separators(models):
                ax.axvline(pos, color='black', linewidth=lw)
        axes[-1].set_xticks(range(len(models)))
        axes[-1].set_xticklabels([pretty(m) for m in models], rotation=35, ha='right',
                                 fontsize=13)
        cb = fig.colorbar(im, ax=axes, fraction=0.06, pad=0.03, orientation='vertical')
        cb.set_label('Spearman r', fontsize=18)
        out = f'heatmap_spearman_T__{mt.replace("mean_pred_", "")}_{loc}.png'

    if transpose:
        # long rotated x labels fill the bottom, so keep the note up top
        fig.suptitle(title_main, fontsize=14, y=1.14)
        fig.text(0.5, 1.02, note, ha='center', va='top', fontsize=11)
    else:
        fig.suptitle(title_main, fontsize=14, y=1.02)
        fig.text(0.5, -0.03, note, ha='center', va='top', fontsize=11)
    stem = os.path.splitext(os.path.join(out_dir, out))[0]
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure to {stem}.png and {stem}.pdf')


def _compute_condition_rp(models, cond, D_by_col, props, n_perm, rng):
    '''Spearman r and Mantel p for one condition: dict prop -> (n_models x 2)
    arrays (col 0 = |Δ|, col 1 = Δ).'''
    mt, loc = cond
    r_val = {p: np.full((len(models), 2), np.nan) for p in props}
    p_val = {p: np.full((len(models), 2), np.nan) for p in props}
    for mi, model in enumerate(models):
        M = get_model_df(model, mt, loc).values.astype(float)
        if FLIP_SIGN[mt]:
            M = -M
        for p in props:
            for j, Dset in enumerate(D_by_col):
                r, pv = mantel(M, Dset[p], n_perm, rng, 'spearman')
                r_val[p][mi, j] = r
                p_val[p][mi, j] = pv
    return r_val, p_val


def make_heatmaps(models, n_perm=4999, seed=0, out_dir='.'):
    '''
    One figure per condition (destab/all, stab/all, destab/core, destab/surface),
    in both normal and transposed orientation, plus two COMBINED figures. Rows/cols
    are models x {|Δ|, Δ} property-difference correlations for V14 and V22. Each cell
    shows Spearman r with Mantel significance asterisks below it. The diagonal is
    excluded from all correlations; destab matrices (incl. BLOSUM) are sign-flipped.
    '''
    prop_df = pd.read_csv('../aa_properties/aminoacid_properties.csv', index_col='abbr')
    props = HEATMAP_PROPS
    D_by_col = [{p: signed_property_diff(p, prop_df, use_abs=True) for p in props},
                {p: signed_property_diff(p, prop_df, use_abs=False) for p in props}]
    rng = np.random.default_rng(seed)

    cache = {}                                   # cond -> (r_val, p_val)
    for cond in CONDITIONS:
        r_val, p_val = _compute_condition_rp(models, cond, D_by_col, props, n_perm, rng)
        cache[cond] = (r_val, p_val)
        vmax = max(np.nanmax(np.abs(r_val[p])) for p in props)
        _plot_heat(cond, models, r_val, p_val, vmax, transpose=False, out_dir=out_dir)
        _plot_heat(cond, models, r_val, p_val, vmax, transpose=True, out_dir=out_dir)

    # # combined figures (2x2: rows=property, cols=condition)
    # make_combined_heatmap(
    #     models, cache,
    #     [('mean_pred_stab', 'all'), ('mean_pred_destab', 'all')],
    #     ['stab / all', 'destab / all'],
    #     'heatmap_combined__stab_destab_all.png', out_dir)
    # make_combined_heatmap(
    #     models, cache,
    #     [('mean_pred_destab', 'core'), ('mean_pred_destab', 'surface')],
    #     ['destab / core', 'destab / surface'],
    #     'heatmap_combined__destab_core_surface.png', out_dir)

    # make_combined_heatmap(
    #     models, cache,
    #     [('mean_all', 'all'), ('mean_all', 'core'), ('mean_all', 'surface')],
    #     ['all', 'core', 'surface'],
    #     'heatmap_combined__all_core_surface.png', out_dir)

    # make_combined_heatmap(
    #     models, cache,
    #     [('mean_all', 'all')],
    #     ['all'],
    #     'heatmap_combined__all.png', out_dir)


def make_combined_heatmap(models, cache, conds, col_titles, out_name, out_dir='.'):
    '''
    Horizontal 1x4 arrangement of (n_models x 2) heatmaps, in the order
        V14/cond0, V14/cond1, V22/cond0, V22/cond1
    Each subplot is titled with its condition; each property (V14, V22) spans its
    pair of subplots as a big centered label below them. One shared colorbar. Cells
    show Spearman r + Mantel stars. destab is sign-flipped.
    '''
    props = HEATMAP_PROPS
    plt.rcParams.update({'font.size': 16})

    # exclude the BLOSUM62 baseline from the combined figures
    keep = [i for i, m in enumerate(models) if m != 'blosum62']
    models = [models[i] for i in keep]

    vmax = max(np.nanmax(np.abs(cache[c][0][p][keep])) for c in conds for p in props)

    # Benjamini-Hochberg FDR across every cell shown in this figure
    # (all properties x all conditions x all models x both difference types)
    q_of = _bh_family({(p, c): cache[c][1][p][keep] for p in props for c in conds})

    panels = [(p, c) for p in props for c in conds]     # V14/c0, V14/c1, V22/c0, V22/c1
    n = len(models)
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(2.7 * len(panels) + 5.5, 0.6 * n + 3.0),
                             squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.28, right=0.90, top=0.86, bottom=0.16, wspace=0.12)

    for k, (p, cond) in enumerate(panels):
        ax = axes[k]
        A, P = cache[cond][0][p][keep], q_of[(p, cond)]
        im = ax.imshow(A, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                _annotate(ax, A[i, j], P[i, j], j, i, vmax, fs=18, show_ns=True)
        ax.set_xticks([0, 1]); ax.set_xticklabels(COL_LABELS, fontsize=22)
        ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        for pos, lw in _model_separators(models):
            ax.axhline(pos, color='black', linewidth=lw)
        ax.set_title(col_titles[k % len(conds)], fontsize=20)
        if k == 0:
            ax.set_yticks(range(n))
            ax.set_yticklabels([pretty(m) for m in models], fontsize=21)
        else:
            ax.set_yticks([])

    # nudge the two property pairs apart to give a visual separation between them
    gap = 0.028
    for k in range(len(panels)):
        pair = k // len(conds)                    # 0 for the first property, 1 for the second
        shift = (-gap if pair == 0 else gap)
        pos = axes[k].get_position()
        axes[k].set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])

    # property label spanning each pair of subplots, as a big centered "xlabel"
    for ri, p in enumerate(props):
        left_ax = axes[ri * len(conds)].get_position()
        right_ax = axes[ri * len(conds) + len(conds) - 1].get_position()
        xc = (left_ax.x0 + right_ax.x1) / 2
        fig.text(xc, left_ax.y0 - 0.09, p, ha='center', va='top',
                 fontsize=24, fontweight='bold')

    cax = fig.add_axes([0.945, 0.2, 0.013, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Spearman r', fontsize=23)
    cb.ax.tick_params(labelsize=19)

    fig.text(0.5, 0.95, r'$\Delta=x(j)-x(i)$ signed;  $|\Delta|$ magnitude;  '
             'diagonal excluded;  '
             f'Mantel test, BH-FDR across figure (* q<{FDR_ALPHA:g})',
             ha='center', fontsize=13)
    # bbox_inches='tight' expands the canvas so the (long) model names on the left
    # are never clipped, without shrinking their font or the heatmap cells.
    stem = os.path.splitext(os.path.join(out_dir, out_name))[0]
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure to {stem}.png and {stem}.pdf')


if __name__ == '__main__':

    n_perm = 4999

    # models present in *every* condition, so the grouped bars line up
    model_sets = [set(os.path.basename(f)[:-4]
                      for f in glob.glob(f'./{mt}/{loc}/matrices/*.csv'))
                  for (mt, loc) in CONDITIONS]
    available = set.intersection(*model_sets)

    order = ['proteinmpnn_v_48_030',
             'hermes_py_050',
             'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
             'neg_ddg',
             'thermompnn',
             'hermes_py_050_ft_mega_thermompnn_ddg_st',
             'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st']
    exclude = {'proteinmpnn_v_48_002', 'hermes_py_050_ft_cdna117k_relaxed_pred'}
    available -= exclude
    # BLOSUM62 as a baseline (top row); it is sign-flipped for destab automatically
    # via FLIP_SIGN
    models = (['blosum62']
              + [m for m in order if m in available]
              + sorted(available - set(order)))

    make_heatmaps(models)
