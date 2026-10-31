
'''
Global ranking of all possible mutations for each antigen, used to look up where
retrospective (known) mutations fall among all mutations HERMES could propose.

This repeats the HERMES prefusion scoring from
`hermes_amortized_suggestions/suggest_high_scoring_mutations_all.py` (the `stabilize_prefusion`
part), with no caps and no site filtering, and produces exactly one CSV per antigen:

    {antigen}/all_scores/{model}.csv

For every residue of the antigen's primary (prefusion) structure and every non-cysteine
substitution, we report delta_logit = logit_mt - logit_wt and a global rank (1 = most
stabilizing, i.e. largest delta_logit), together with the structural context (sec_struc,
sasa). No sasa / burial filter is applied: all sites are always present.

Only the prefusion (primary) structure is scored, because that is the single analysis that
is well defined for every antigen here -- ha has only one resolved structure (see
ha/POSTFUSION.md) and sars_cov_2 is pinned to 6VSB (see sars_cov_2/pdb_and_chain.txt), so a
pre/post comparison is not available for them. A single representative chain (A) is used per
structure to avoid duplicating rows across the homo-oligomer copies.
'''

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse

AMINOACIDS_NO_C = 'GPAVILMFYWSTNQRHKDE'

# BLOSUM62[wt][mt] substitution score (same matrix as
# hermes_amortized_suggestions/suggest_from_blosum.py); higher = more favorable substitution.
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

# antigen -> (pdb, chain) of the primary (prefusion) structure to score
ANTIGEN_TO_STRUCTURE = {
    'rsv_f':      ('4jhw_trimer', 'A'),
    'denv_e':     ('1OAN',        'A'),
    'sars_cov_2': ('6VSB',        'A'),
    'hmpv_f':     ('5WB0_trimer', 'A'),
    'ha':         ('7VDF',        'A'),
}

ANTIGEN_TO_PRETTY_NAME = {
    'rsv_f': 'RSV-F',
    'ha': 'HA',
    'hmpv_f': 'hMPV-F',
    'denv_e': 'DENV-E',
    'sars_cov_2': 'SARS-CoV-2',
}

BASE_INFO_COLUMNS = ['pdb', 'chain', 'resname', 'resnum', 'insertion_code']
EXTRA_INFO_COLUMNS = ['sec_struc', 'sasa']
ALL_INFO_COLUMNS = BASE_INFO_COLUMNS + EXTRA_INFO_COLUMNS

DEFAULT_MODELS = ['hermes_py_050_ft_casp12_perc0p5_relaxed_pred']

# ProteinMPNN all-sites scores, read from {antigen}/results_all_sites/{PROTEINMPNN_MODEL}.csv.
# Only antigens for which this all-sites file exists get a ProteinMPNN curve (currently rsv_f, denv_e).
PROTEINMPNN_MODEL = 'proteinmpnn_v_48_030'


def global_ranks(antigen, model):
    '''All mutations at all sites of the antigen's primary structure, globally ranked by delta_logit.'''

    # load results and structural info (sec_struc and sasa)
    df_results = pd.read_csv(f'./{antigen}/results_all_sites/{model}.csv')
    df_info = pd.read_csv(f'./{antigen}/structural_info.csv')
    df_base = pd.merge(df_results, df_info, how='inner', on=BASE_INFO_COLUMNS)

    # isolate the primary (prefusion) structure and a single representative chain
    pdb, chain = ANTIGEN_TO_STRUCTURE[antigen]
    df_base = df_base.loc[(df_base['pdb'] == pdb) & (df_base['chain'] == chain)]

    # construct all mutations df -- every site, no sasa / burial filter
    df = []
    for _, row in df_base.iterrows():

        resnum = row['resnum']
        wt_aa = row['resname']

        if wt_aa == 'C':
            continue

        wt_logit = row[f'logit_{wt_aa}']

        for mt_aa in AMINOACIDS_NO_C:
            if mt_aa == wt_aa: continue
            newrow = row[ALL_INFO_COLUMNS]
            mt_logit = row[f'logit_{mt_aa}']
            newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
            newrow['delta_logit'] = mt_logit - wt_logit
            df.append(newrow)

    df = pd.DataFrame(df)

    # global rank: most stabilizing (largest delta_logit) first
    df = df.sort_values('delta_logit', ascending=False).reset_index(drop=True)
    df['rank'] = np.arange(1, len(df) + 1)

    df = df[['pdb', 'chain', 'mutation', 'resnum', 'delta_logit', 'rank'] + EXTRA_INFO_COLUMNS]

    outdir = f'{antigen}/all_scores'
    os.makedirs(outdir, exist_ok=True)
    outpath = f'{outdir}/{model}.csv'
    df.to_csv(outpath, index=False)
    print(f'{antigen} [{model}]: wrote {len(df)} mutations over '
          f"{df['resnum'].nunique()} sites to {outpath}")


def recall_curve(antigen, model):
    '''Recall of positive mutations as a function of the number of top-ranked mutations.

    All mutations are ranked globally by delta_logit (most stabilizing first). For each
    k = 1..T (T = total number of mutations, ~ S*19), we count how many of the antigen's
    positive mutations (from mutations.csv) are among the top-k mutations.
    Returns (x_frac, y_frac, N, T) where x_frac = k/T and y_frac = recovered/N.
    '''

    df = pd.read_csv(f'{antigen}/all_scores/{model}.csv')
    T = len(df)  # total number of mutations
    mut_to_rank = dict(zip(df['mutation'], df['rank']))

    # positive mutations for this antigen, restricted to the scored structure
    pdb, chain = ANTIGEN_TO_STRUCTURE[antigen]
    muts = pd.read_csv(f'{antigen}/mutations.csv')
    muts = muts.loc[(muts['type'] == 'positive') & (muts['pdb'] == pdb) & (muts['chain'] == chain)]
    N = len(muts)

    # global rank of each positive mutation (inf if the exact mutation was not scored)
    pos_ranks = muts['mutation'].map(lambda m: mut_to_rank.get(m, np.inf)).values.astype(float)

    missing = int(np.isinf(pos_ranks).sum())
    if missing:
        print(f'  WARNING [{antigen}]: {missing}/{N} positive mutations not found in all_scores '
              f'(wt/numbering mismatch?); they can never be recovered.')

    # recovered(k) = number of positive mutations whose global rank <= k
    ks = np.arange(1, T + 1)
    sorted_pr = np.sort(pos_ranks[np.isfinite(pos_ranks)])
    recovered = np.searchsorted(sorted_pr, ks, side='right')
    return ks / T, recovered / N, N, T


def blosum_recall_curve(antigen, model):
    '''Same as recall_curve, but mutations are ranked by BLOSUM62 substitution score
    (most favorable / highest score first) instead of HERMES delta_logit.

    The mutation universe (T) and positive set (N) are exactly those used by recall_curve,
    so the two curves are directly comparable. BLOSUM62 scores are integers, so there are
    many ties; the curve is drawn as the expected recall under random tie-breaking, which is
    the piecewise-linear curve through the tie-group boundaries (at a tie group, taking a
    fraction of its mutations recovers, in expectation, the same fraction of its positives).
    Returns (x_frac, y_frac, N, T).
    '''

    # same mutation universe as the HERMES curve
    df = pd.read_csv(f'{antigen}/all_scores/{model}.csv')
    T = len(df)

    # BLOSUM62 score of each mutation (mutation string is '{wt}{resnum}{mt}')
    blosum = df['mutation'].map(lambda m: BLOSUM62[m[0]][m[-1]]).values.astype(float)

    # positive mutations for this antigen, restricted to the scored structure (same as recall_curve)
    pdb, chain = ANTIGEN_TO_STRUCTURE[antigen]
    muts = pd.read_csv(f'{antigen}/mutations.csv')
    muts = muts.loc[(muts['type'] == 'positive') & (muts['pdb'] == pdb) & (muts['chain'] == chain)]
    N = len(muts)
    is_pos = df['mutation'].isin(set(muts['mutation'])).values.astype(float)

    # accumulate counts over tie groups, from most to least favorable BLOSUM62 score
    distinct_scores = np.unique(blosum)[::-1]  # descending
    x = [0.0]
    y = [0.0]
    cum_count = 0.0
    cum_pos = 0.0
    for s in distinct_scores:
        mask = blosum == s
        cum_count += mask.sum()
        cum_pos += is_pos[mask].sum()
        x.append(cum_count / T)
        y.append(cum_pos / N)

    return np.array(x), np.array(y), N, T


def proteinmpnn_recall_curve(antigen, pmpnn_model=PROTEINMPNN_MODEL):
    '''Same as recall_curve, but mutations are ranked by ProteinMPNN score instead of HERMES delta_logit.

    ProteinMPNN is carried exactly like HERMES: every non-cysteine substitution at every site of the
    antigen's primary (prefusion) structure is ranked globally by its score (most favorable first),
    which for ProteinMPNN is log_p_mt - log_p_wt (column 'log_p_mt__minus__log_p_wt'). The positive set
    is identical to the one used by recall_curve, so the curves are directly comparable.

    The all-sites ProteinMPNN scores are read from {antigen}/results_all_sites/{pmpnn_model}.csv. If that
    file does not exist for this antigen (ProteinMPNN was only scored at the known mutations, not all
    sites), returns None and the antigen simply gets no ProteinMPNN curve.
    Returns (x_frac, y_frac, N, T) or None.
    '''

    path = f'{antigen}/results_all_sites/{pmpnn_model}.csv'
    if not os.path.exists(path):
        return None

    pdb, chain = ANTIGEN_TO_STRUCTURE[antigen]

    # all non-cysteine substitutions on the primary structure, same universe exclusions as global_ranks
    df = pd.read_csv(path)
    df = df.loc[df['pdb'] == pdb].copy()
    wt_aa = df['mutation'].str[0]
    mt_aa = df['mutation'].str[-1]
    keep = wt_aa.isin(set(AMINOACIDS_NO_C)) & mt_aa.isin(set(AMINOACIDS_NO_C))
    df = df.loc[keep]

    # global rank: most favorable (largest log_p_mt - log_p_wt) first
    df = df.sort_values('log_p_mt__minus__log_p_wt', ascending=False).reset_index(drop=True)
    T = len(df)
    mut_to_rank = dict(zip(df['mutation'], np.arange(1, T + 1)))

    # same positive set as recall_curve
    muts = pd.read_csv(f'{antigen}/mutations.csv')
    muts = muts.loc[(muts['type'] == 'positive') & (muts['pdb'] == pdb) & (muts['chain'] == chain)]
    N = len(muts)

    pos_ranks = muts['mutation'].map(lambda m: mut_to_rank.get(m, np.inf)).values.astype(float)
    missing = int(np.isinf(pos_ranks).sum())
    if missing:
        print(f'  WARNING [{antigen}] ProteinMPNN: {missing}/{N} positive mutations not found in '
              f'all-sites scores; they can never be recovered.')

    ks = np.arange(1, T + 1)
    sorted_pr = np.sort(pos_ranks[np.isfinite(pos_ranks)])
    recovered = np.searchsorted(sorted_pr, ks, side='right')
    return ks / T, recovered / N, N, T


def auc_of_curve(x, y):
    '''Area under a recall curve (trapezoidal), over the fraction axis x in [0, 1].

    The curve is the one drawn in the figure: y = fraction of positives recovered vs
    x = fraction of top-ranked mutations. A perfect ranker -> AUC 1, random ranking -> AUC 0.5.
    The origin (0, 0) is prepended if the curve does not already start there.
    '''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.nan
    if x[0] > 0:
        x = np.concatenate(([0.0], x))
        y = np.concatenate(([0.0], y))
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


# ranking methods shown as the 3 bars per antigen in the AUC panel, with their bar colors (grayscale,
# echoing the gray line-style proxies in the curve legend). Order sets the left-to-right bar order.
BAR_MODELS = ['HERMES-amortized', 'BLOSUM62', 'ProteinMPNN']
BAR_COLORS = {'HERMES-amortized': '#3b3b3b', 'BLOSUM62': '#8c8c8c', 'ProteinMPNN': '#d0d0d0'}


def make_recall_figure(antigens, model):
    '''Two-panel figure: (left) fraction of recovered mutations vs fraction of top-ranked mutations,
    one curve per antigen and ranking method; (right) the area under each recall curve (AUC) as a
    grouped bar plot, one cluster of 3 bars (HERMES-amortized, BLOSUM62, ProteinMPNN) per antigen.'''

    fontsize = 26  # bumped up by 3 again
    colors = plt.get_cmap('tab10').colors

    fig, (ax, ax_bar) = plt.subplots(2, 1, figsize=(13, 15),
                                     gridspec_kw={'height_ratios': [1, 1]})

    antigen_handles = []
    aucs = {}  # antigen -> {method: AUC}
    for idx, antigen in enumerate(antigens):
        color = colors[idx % len(colors)]
        # HERMES-amortized ranking (solid)
        x, y, N, T = recall_curve(antigen, model)
        h, = ax.plot(x, y, color=color, linewidth=2,
                     label=f'{ANTIGEN_TO_PRETTY_NAME[antigen]}  (M={N}, T={T})')
        antigen_handles.append(h)
        # BLOSUM62 ranking (dashed, same color)
        xb, yb, _, _ = blosum_recall_curve(antigen, model)
        ax.plot(xb, yb, color=color, linewidth=2, linestyle='--')
        a = {'HERMES-amortized': auc_of_curve(x, y), 'BLOSUM62': auc_of_curve(xb, yb)}
        # ProteinMPNN ranking (dash-dot, same color), only where all-sites scores exist
        pmpnn = proteinmpnn_recall_curve(antigen)
        if pmpnn is not None:
            xp, yp, _, _ = pmpnn
            ax.plot(xp, yp, color=color, linewidth=2, linestyle='-.')
            a['ProteinMPNN'] = auc_of_curve(xp, yp)
        else:
            a['ProteinMPNN'] = np.nan
        aucs[antigen] = a

    # random-ranking baseline: expected recall equals the fraction of mutations selected
    rand_handle, = ax.plot([0, 1], [0, 1], color='black', linestyle=':', linewidth=2, label='Random')

    # proxy handles explaining the line styles (color still encodes the antigen)
    style_handles = [
        Line2D([0], [0], color='gray', linewidth=2, linestyle='-', label='HERMES-amortized (solid)'),
        Line2D([0], [0], color='gray', linewidth=2, linestyle='--', label='BLOSUM62 (dashed)'),
        Line2D([0], [0], color='gray', linewidth=2, linestyle='-.', label='ProteinMPNN (dash-dot)'),
    ]

    ax.set_title(r'HERMES-$\mathit{amortized}$', fontsize=fontsize + 2)
    ax.set_xlabel('fraction of top-ranked mutations\nin prefusion structure', fontsize=fontsize)
    ax.set_ylabel('fraction of recovered\npositive mutations', fontsize=fontsize)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=fontsize - 2)

    # semi-transparent dashed grid
    ax.grid(True, linestyle='--', alpha=0.5)

    # ---- right panel: grouped AUC bars, one cluster of 3 bars per antigen ----
    xpos = np.arange(len(antigens))
    n_models = len(BAR_MODELS)
    width = 0.8 / n_models
    for j, mdl in enumerate(BAR_MODELS):
        heights = [aucs[a].get(mdl, np.nan) for a in antigens]
        offs = (j - (n_models - 1) / 2) * width
        ax_bar.bar(xpos + offs, heights, width, color=BAR_COLORS[mdl],
                   edgecolor='black', linewidth=0.8, label=mdl)
    # random-ranking AUC baseline (= 0.5)
    ax_bar.axhline(0.5, color='black', linestyle=':', linewidth=2, label='Random (0.5)')

    ax_bar.set_title('Ranking quality', fontsize=fontsize + 2)
    ax_bar.set_ylabel('AUC (area under recall curve)', fontsize=fontsize - 4)
    ax_bar.set_xticks(xpos)
    ax_bar.set_xticklabels([ANTIGEN_TO_PRETTY_NAME[a] for a in antigens],
                           rotation=30, ha='right', fontsize=fontsize - 6)
    ax_bar.set_ylim(0, 1.18)
    ax_bar.tick_params(axis='y', labelsize=fontsize - 4)
    ax_bar.grid(True, axis='y', linestyle='--', alpha=0.5)

    # panel A pinned top-left (legend sits beside it, up top); panel B centered horizontally in the figure
    ax.set_position([0.12, 0.60, 0.54, 0.35])
    ax_bar.set_position([0.23, 0.06, 0.54, 0.35])

    # shared legend for the curve panel, in the top-right right next to panel A, with the meaning of M and T
    leg = fig.legend(handles=antigen_handles + [rand_handle] + style_handles,
                     loc='upper left', bbox_to_anchor=(0.68, 0.95), fontsize=fontsize - 3, framealpha=0.9)

    # model legend for the bar panel, in the headroom above the bars (which never exceed 1.0)
    from matplotlib.patches import Patch
    model_legend_handles = [Patch(facecolor=BAR_COLORS[m], edgecolor='black', label=m) for m in BAR_MODELS]
    model_legend_handles.append(Line2D([0], [0], color='black', linestyle=':', linewidth=2, label='Random (0.5)'))
    model_leg = ax_bar.legend(handles=model_legend_handles, loc='upper center',
                              bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=fontsize - 8, framealpha=0.9)

    txt = fig.text(0.68, 0.58, 'M = number of positive mutations\nT = total number of mutations',
                   ha='left', va='top', fontsize=fontsize - 4)

    # bold uppercase panel labels in the top-left of each subplot
    ax.text(-0.12, 1.06, 'A', transform=ax.transAxes, fontsize=fontsize + 10,
            fontweight='bold', va='top', ha='left')
    ax_bar.text(-0.12, 1.06, 'B', transform=ax_bar.transAxes, fontsize=fontsize + 10,
                fontweight='bold', va='top', ha='left')

    for ext in ['png', 'pdf']:
        outpath = f'recall_vs_top_ranked_sites__{model}.{ext}'
        fig.savefig(outpath, dpi=200, bbox_inches='tight', bbox_extra_artists=[leg, model_leg, txt])
        print(f'wrote figure to {outpath}')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('antigens', type=str, nargs='*',
                        help=f'antigens to process (default: all -> {list(ANTIGEN_TO_STRUCTURE.keys())})')
    parser.add_argument('--models', type=str, nargs='+', default=DEFAULT_MODELS,
                        help='model name(s); each is read from {antigen}/results_all_sites/{model}.csv')
    args = parser.parse_args()

    antigens = args.antigens or list(ANTIGEN_TO_STRUCTURE.keys())
    unknown = [a for a in antigens if a not in ANTIGEN_TO_STRUCTURE]
    if unknown:
        parser.error(f'unknown antigen(s): {unknown}; choose from {list(ANTIGEN_TO_STRUCTURE.keys())}')

    for antigen in antigens:
        for model in args.models:
            global_ranks(antigen, model)

    # one figure per model, with one recall panel per antigen
    for model in args.models:
        make_recall_figure(antigens, model)
