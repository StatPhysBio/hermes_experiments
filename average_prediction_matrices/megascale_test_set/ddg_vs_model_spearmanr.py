
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import rankdata, spearmanr, pearsonr

from property_importance_analysis import get_model_df, AMINOACIDS, pretty
# single source of truth for the multiple-testing correction and the significance
# marker (single star at BH-FDR q < 0.05); see mantel_methods.md
from signed_directionality_analysis import benjamini_hochberg, _stars, FDR_ALPHA

N_AA = len(AMINOACIDS)
OFF = ~np.eye(N_AA, dtype=bool)      # ordered off-diagonal pairs (380)


def robust_spearmanr(df_matrix1, df_matrix2, return_points=False, exclude_diagonal=True):

    matrix1 = df_matrix1.values.copy()
    matrix2 = df_matrix2.values.copy()

    if exclude_diagonal:
        for i in range(20):
            matrix1[i, i] = np.nan
            matrix2[i, i] = np.nan

    matrix1_flat = matrix1.flatten()
    matrix2_flat = matrix2.flatten()

    # they differ sometimes because two properties have a NaN
    mask1 = ~np.isnan(matrix1_flat)
    mask2 = ~np.isnan(matrix2_flat)
    mask = np.logical_and(mask1, mask2)

    matrix1_flat = matrix1_flat[mask]
    matrix2_flat = matrix2_flat[mask]

    return_value = spearmanr(matrix1_flat, matrix2_flat)
    
    if return_points:
        return_value = (return_value, (matrix1_flat, matrix2_flat))

    return return_value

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
    moves with the relabelling). Non-finite entries of D are dropped too.
    '''
    d_full = D[OFF]

    def corr(m_vals):
        finite = np.isfinite(m_vals) & np.isfinite(d_full)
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


def plot_heatmaps(rho_mat, qval_mat, base_model, models, out, transpose=False,
                  sep_after=(), panel_titles=None, fontsize=16, model_fontsize=15):
    '''
    One heatmap per condition, all on a single Blues scale (0 to max) with a
    shared colorbar. Default: len(conds) heatmaps of shape 1 x len(models),
    stacked vertically. transpose=True: len(conds) heatmaps of shape
    len(models) x 1, side by side, with the model names as horizontal y labels.
    Condition labels are left off on purpose (added by hand later).

    sep_after: model names after which to draw a black separator line, to set
    the Megascale-trained models apart from the rest.
    panel_titles: one title per condition, drawn above each heatmap.
    '''
    n_conds, n_models = rho_mat.shape
    vmin, vmax = 0.0, np.nanmax(rho_mat)

    if transpose:
        figsize = (1.45 * n_conds + 0.2, 0.5 * n_models + 0.2)
    else:
        figsize = (1.35 * n_models, 0.62 * n_conds + 0.2)

    fig, axes = plt.subplots(1 if transpose else n_conds,
                             n_conds if transpose else 1,
                             figsize=figsize, squeeze=False)
    axes = axes.ravel()

    for i in range(n_conds):
        ax = axes[i]
        vals = rho_mat[i]
        im = ax.imshow(vals[:, None] if transpose else vals[None, :],
                       cmap='Blues', vmin=vmin, vmax=vmax, aspect='auto')

        for j in range(n_models):
            rho, q = rho_mat[i, j], qval_mat[i, j]
            # white text on the dark end of the colormap
            color = 'white' if (rho - vmin) / (vmax - vmin) > 0.55 else 'black'
            x, y = (0, j) if transpose else (j, 0)
            ax.text(x, y, f'{rho:.2f} {_stars(q)}',
                    ha='center', va='center', color=color, fontsize=fontsize)

        if panel_titles is not None:
            ax.set_title(panel_titles[i], fontsize=fontsize, pad=8)

        # separator lines between groups of models (drawn on the cell boundary)
        for m in sep_after:
            pos = models.index(m) + 0.5
            (ax.axhline if transpose else ax.axvline)(pos, color='black', linewidth=2.5)

        # the single-element axis gets no ticks: it is labelled once for the whole
        # figure below, with what everything is correlated against
        if transpose:
            ax.set_xticks([])
            ax.set_yticks(np.arange(n_models))
            ax.set_yticklabels([pretty(m) for m in models] if i == 0 else [],
                               fontsize=model_fontsize)
        else:
            ax.set_yticks([])
            ax.set_xticks(np.arange(n_models))
            ax.set_xticklabels([pretty(m) for m in models] if i == n_conds - 1 else [],
                               rotation=30, ha='right', fontsize=model_fontsize)
        ax.tick_params(length=0)

    # colorbar in its own axes, spanning all panels, so the heatmaps keep their size
    if transpose:
        fig.subplots_adjust(top=0.99 if panel_titles is None else 0.92,
                            bottom=0.10, left=0.01, right=0.87, wspace=0.15)
    else:
        fig.subplots_adjust(top=0.99, bottom=0.01, left=0.06, right=0.87, hspace=0.22)
    p_first, p_last = axes[0].get_position(), axes[-1].get_position()

    # single label for all the panels, centred on the heatmaps (not on the figure,
    # which is off-centre because of the model names and the colorbar)
    if transpose:
        fig.text(0.5 * (p_first.x0 + p_last.x1), p_last.y0 - 0.025, pretty(base_model),
                 ha='center', va='top', fontsize=model_fontsize)
    else:
        fig.text(p_first.x0 - 0.008, 0.5 * (p_first.y1 + p_last.y0), pretty(base_model),
                 ha='right', va='center', fontsize=model_fontsize)
    # width/pad given in inches so the bar stays the same size whatever the
    # figure width ends up being (which depends on the number of conditions)
    cax = fig.add_axes((p_last.x1 + 0.16 / figsize[0], p_last.y0,
                        0.15 / figsize[0], p_first.y1 - p_last.y0))
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r'Spearman $r$', fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize - 2)

    out_pdf = os.path.splitext(out)[0] + '.pdf'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure to {out} and {out_pdf}')


if __name__ == '__main__':

    base_model = 'neg_ddg'
    models = ['proteinmpnn_v_48_030', 'hermes_py_050',
                'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
                'thermompnn',
                'hermes_py_050_ft_mega_thermompnn_ddg_st',
                'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st']
    
    # conds = [('mean_pred_stab', 'all'),
    #             ('mean_pred_destab', 'all'),
    #             ('mean_pred_destab', 'core'),
    #             ('mean_pred_destab', 'surface')]

    conds = [('mean_all', 'all'),
             ('mean_all', 'core'),
             ('mean_all', 'surface')]


    n_perm = 4999
    seed = 0

    rho_mat = np.full((len(conds), len(models)), np.nan)
    pval_mat = np.full((len(conds), len(models)), np.nan)

    for i, (mt, loc) in enumerate(conds):

        base_M = get_model_df(base_model, mt, loc)

        for j, model in enumerate(models):

            M = get_model_df(model, mt, loc)

            sr, _ = robust_spearmanr(base_M, M, exclude_diagonal=True)

            # Mantel: permute the amino-acid labels of the model matrix, keeping
            # the ddG matrix fixed, so the p-value accounts for the fact that the
            # 380 ordered pairs are not independent observations.
            _, p_mantel = mantel(M.values.astype(float), base_M.values.astype(float),
                                 n_perm=n_perm, rng=np.random.default_rng(seed),
                                 method='spearman')

            rho_mat[i, j] = sr
            pval_mat[i, j] = p_mantel

            print(f'{mt:17s} {loc:8s} {model:55s} rho={sr:+.3f}  p_mantel={p_mantel:.4f}')

    # Benjamini-Hochberg FDR across every cell of the figure
    # (all conditions x all models); see mantel_methods.md
    qval_mat = benjamini_hochberg(pval_mat)
    print(f'\n--- BH-FDR over {pval_mat.size} tests (q < {FDR_ALPHA:g} -> *) ---')
    for i, (mt, loc) in enumerate(conds):
        for j, model in enumerate(models):
            print(f'{mt:17s} {loc:8s} {model:55s} rho={rho_mat[i, j]:+.3f}  '
                  f'p={pval_mat[i, j]:.4f}  q={qval_mat[i, j]:.4f} {_stars(qval_mat[i, j])}')

    # black line separating the models not trained on Megascale from those that are
    sep_after = ('hermes_py_050_ft_casp12_perc0p5_relaxed_pred',)

    print()
    # plot_heatmaps(rho_mat, pval_mat, base_model, models,
    #               'ddg_vs_model_spearmanr_heatmaps.png', sep_after=sep_after)
    plot_heatmaps(rho_mat, qval_mat, base_model, models,
                  'ddg_vs_model_spearmanr_heatmaps_T.png', transpose=True,
                  sep_after=sep_after, panel_titles=[loc for _, loc in conds])

