
'''
Recall of pre-fusion stabilizing mutations, in the standard 0-1 scale, split by antigen,
for HERMES-amortized and ProteinMPNN -- plotted against each model's sequence similarity
to its own training data.

Recall definitions (identical to the ones summarized in make_latex_table.py, but normalized
to [0, 1] and computed per antigen instead of pooled):

    recall@3  = frac. of positive mutations with r_mt < r_wt and r_mt <= 3
    recall@6  = frac. of positive mutations with r_mt < r_wt and r_mt <= 6
    recall    = frac. of positive mutations with r_mt < r_wt

The question the figure answers: do antigens more similar to a model's training data
get better recall from that model?
'''

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from scipy.stats import spearmanr, pearsonr
from statsmodels.stats.proportion import proportion_confint


# ============================================================
# Config
# ============================================================

ANTIGENS = ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']

ANTIGEN_TO_PRETTY_NAME = {
    'rsv_f': 'RSV-F',
    'ha': 'HA',
    'hmpv_f': 'hMPV-F',
    'denv_e': 'DENV-E',
    'sars_cov_2': 'SARS-CoV-2',
}

HERMES_AMORTIZED = 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'
PROTEINMPNN = 'proteinmpnn_v_48_030'

MODELS = [HERMES_AMORTIZED, PROTEINMPNN]

MODEL_TO_PRETTY_NAME = {
    HERMES_AMORTIZED: 'HERMES' + r'-$\mathit{amortized}$ 0.50',
    PROTEINMPNN: 'ProteinMPNN 0.30',
}

# which training set each model is compared against
MODEL_TO_TRAINING_SET = {
    HERMES_AMORTIZED: 'CASP12',
    PROTEINMPNN: 'ProteinMPNN',
}

color_list = cm.get_cmap('tab20').colors
red = color_list[6]
gray = color_list[14]

# same colors these two models get everywhere else in the paper
MODEL_TO_COLOR = {
    HERMES_AMORTIZED: red,
    PROTEINMPNN: gray,
}

# ------------------------------------------------------------
# Sequence similarity of each antigen to each training set.
# Transcribed from the antigen-vs-training-data BLAST table:
# (query length, hit length, % similarity) for CASP12 (= HERMES-amortized's
# training data) and for the ProteinMPNN training data.
# ------------------------------------------------------------

SIMILARITY_TABLE = {
    #                query_len   CASP12 (hit_len, %sim)   ProteinMPNN (hit_len, %sim)
    'rsv_f':      dict(query_length=574,  CASP12=(481, 76.0),  ProteinMPNN=(414, 65.0)),
    'ha':         dict(query_length=550,  CASP12=(317, 45.8),  ProteinMPNN=(515, 78.5)),
    'hmpv_f':     dict(query_length=530,  CASP12=(481, 33.0),  ProteinMPNN=(414, 27.9)),
    'denv_e':     dict(query_length=394,  CASP12=(394, 96.4),  ProteinMPNN=(402, 98.0)),
    'sars_cov_2': dict(query_length=1288, CASP12=(46,   3.3),  ProteinMPNN=(1274, 98.9)),
}

RECALL_METRICS = [
    ('recall@3', 'recall @ 3'),
    ('recall@6', 'recall @ 6'),
    ('recall',   'recall'),
]

OUT_DIR = 'plots'
FONTSIZE = 20


# ============================================================
# Recall computation
# ============================================================

def filter_only_positive(df, antigen):
    '''Keep only the experimentally-verified stabilizing ("positive") mutations.
    Same procedure as in make_latex_table.py, so counts stay comparable.'''
    df_base = pd.read_csv(f'./{antigen}/mutations.csv')
    df_base = df_base.loc[:, ['mutation', 'type']]
    if 'type' in df.columns:
        df = df.drop(columns=['type'], inplace=False)
    df = df.merge(df_base, on=['mutation'])
    return df.loc[df['type'] == 'positive']


def compute_recalls(df):
    '''0-1 recall values from the wt/mt rank columns.'''
    r_wt = df['rank_wt'].values.astype(int)
    r_mt = df['rank_mt'].values.astype(int)
    n = len(df)

    improved = r_mt < r_wt
    counts = {
        'recall@3': int(np.sum(improved & (r_mt <= 3))),
        'recall@6': int(np.sum(improved & (r_mt <= 6))),
        'recall':   int(np.sum(improved)),
    }
    return counts, n


def build_recall_table():
    rows = []
    for antigen in ANTIGENS:
        results_dir = f'./{antigen}/results'
        for model in MODELS:
            df = filter_only_positive(pd.read_csv(os.path.join(results_dir, f'{model}.csv')), antigen)
            counts, n = compute_recalls(df)

            sim_entry = SIMILARITY_TABLE[antigen]
            training_set = MODEL_TO_TRAINING_SET[model]
            hit_length, perc_similarity = sim_entry[training_set]

            row = {
                'antigen': antigen,
                'antigen_pretty': ANTIGEN_TO_PRETTY_NAME[antigen],
                'model': model,
                'model_pretty': MODEL_TO_PRETTY_NAME[model],
                'training_set': training_set,
                'query_length': sim_entry['query_length'],
                'hit_length': hit_length,
                'coverage': hit_length / sim_entry['query_length'],
                'perc_similarity': perc_similarity,
                'num_mutations': n,
            }
            for metric, _ in RECALL_METRICS:
                k = counts[metric]
                lo, hi = proportion_confint(k, n, alpha=0.05, method='wilson')
                row[f'num_{metric}'] = k
                row[metric] = k / n
                row[f'{metric}_ci_low'] = lo
                row[f'{metric}_ci_high'] = hi
            rows.append(row)

    df_out = pd.DataFrame(rows)

    # pooled-across-antigens recall, for reference
    pooled_rows = []
    for model in MODELS:
        sub = df_out.loc[df_out['model'] == model]
        n_tot = int(sub['num_mutations'].sum())
        row = {'antigen': 'ALL', 'antigen_pretty': 'all antigens', 'model': model,
               'model_pretty': MODEL_TO_PRETTY_NAME[model],
               'training_set': MODEL_TO_TRAINING_SET[model],
               'query_length': np.nan, 'hit_length': np.nan, 'coverage': np.nan,
               'perc_similarity': np.nan, 'num_mutations': n_tot}
        for metric, _ in RECALL_METRICS:
            k = int(sub[f'num_{metric}'].sum())
            lo, hi = proportion_confint(k, n_tot, alpha=0.05, method='wilson')
            row[f'num_{metric}'] = k
            row[metric] = k / n_tot
            row[f'{metric}_ci_low'] = lo
            row[f'{metric}_ci_high'] = hi
        pooled_rows.append(row)

    return df_out, pd.DataFrame(pooled_rows)


# ============================================================
# Correlations
# ============================================================

def compute_correlations(df):
    '''Spearman + Pearson of (similarity to own training data) vs recall,
    per model and pooled over both models.'''
    recs = []
    for metric, _ in RECALL_METRICS:
        for model in MODELS + ['pooled']:
            sub = df if model == 'pooled' else df.loc[df['model'] == model]
            x = sub['perc_similarity'].values
            y = sub[metric].values
            if len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
                rho, p_rho, r, p_r = np.nan, np.nan, np.nan, np.nan
            else:
                rho, p_rho = spearmanr(x, y)
                r, p_r = pearsonr(x, y)
            recs.append({'metric': metric, 'model': model, 'n_points': len(sub),
                         'spearman_rho': rho, 'spearman_p': p_rho,
                         'pearson_r': r, 'pearson_p': p_r})
    return pd.DataFrame(recs)


# ============================================================
# Figure
# ============================================================

def _declutter_labels(ax, xs, ys, labels, color, fontsize, reserved=()):
    '''Place point labels with simple greedy collision avoidance, in axes coords.'''
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    def to_ax(x, y):
        return (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)

    def overlaps(a, b):
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    if not hasattr(ax, '_label_boxes'):
        ax._label_boxes = list(reserved)

    def overlap_area(a, b):
        return (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
                max(0.0, min(a[3], b[3]) - max(a[1], b[1])))

    # ordered nearest-reading first: to the right of the dot, then directly above /
    # below it, then to its left.  Anything further away reads as belonging to a
    # different dot, so the far candidates come last.
    candidates = [(0.014, 0.008, 'left', 'bottom'), (0.014, -0.008, 'left', 'top'),
                  (0.0, 0.028, 'center', 'bottom'), (0.0, -0.028, 'center', 'top'),
                  (-0.014, 0.008, 'right', 'bottom'), (-0.014, -0.008, 'right', 'top'),
                  (0.0, 0.062, 'center', 'bottom'), (0.0, -0.062, 'center', 'top'),
                  (0.014, 0.055, 'left', 'bottom'), (0.014, -0.055, 'left', 'top')]

    # approximate label extent in axes fractions, from the real axes size
    fig = ax.get_figure()
    ax_w_in = fig.get_size_inches()[0] * ax.get_position().width
    ax_h_in = fig.get_size_inches()[1] * ax.get_position().height

    for x, y, lab in zip(xs, ys, labels):
        ax_x, ax_y = to_ax(x, y)
        w = (0.58 * fontsize / 72) / ax_w_in * len(lab) + 0.012
        h = (1.4 * fontsize / 72) / ax_h_in

        scored = []
        for dx, dy, ha, va in candidates:
            cx, cy = ax_x + dx, ax_y + dy
            left = {'left': cx, 'right': cx - w, 'center': cx - w / 2}[ha]
            bottom = cy if va == 'bottom' else cy - h
            box = (left, bottom, left + w, bottom + h)
            out = (max(0.0, 0.005 - box[0]) + max(0.0, box[2] - 0.995) +
                   max(0.0, 0.005 - box[1]) + max(0.0, box[3] - 0.995))
            ovl = sum(overlap_area(box, p) for p in ax._label_boxes)
            scored.append((out > 0, ovl > 0, out * 10 + ovl, (dx, dy, ha, va, box)))
            if out == 0 and ovl == 0:
                break

        scored.sort(key=lambda s: (s[0], s[1], s[2]))
        chosen = scored[0][3]

        ax._label_boxes.append(chosen[4])
        ax.text(ax_x + chosen[0], ax_y + chosen[1], lab, transform=ax.transAxes,
                ha=chosen[2], va=chosen[3], fontsize=fontsize, color=color)


def make_figure(df, corr_df, filename):

    fig, axs = plt.subplots(figsize=(19.5, 8.0), ncols=len(RECALL_METRICS), nrows=1)
    plt.subplots_adjust(left=0.055, right=0.962, top=0.815, bottom=0.235, wspace=0.22)

    for j, ((metric, metric_label), ax) in enumerate(zip(RECALL_METRICS, axs)):

        ax.set_xlim(-7, 128)
        ax.set_ylim(-0.16, 1.18)

        fits, points = {}, {}
        for model in MODELS:
            sub = df.loc[df['model'] == model].set_index('antigen').loc[ANTIGENS]
            xs = sub['perc_similarity'].values
            ys = sub[metric].values
            points[model] = (xs, ys)
            ax.scatter(xs, ys, s=190, color=MODEL_TO_COLOR[model],
                       edgecolor='white', linewidth=1.8, zorder=3,
                       label=MODEL_TO_PRETTY_NAME[model])
            # least-squares guide line -- descriptive only, n = 5
            if len(np.unique(xs)) > 1:
                slope, intercept = np.polyfit(xs, ys, 1)
                fits[model] = (slope, intercept)
                xline = np.linspace(0, 100, 10)
                ax.plot(xline, slope * xline + intercept, ls='--', lw=2.0,
                        color=MODEL_TO_COLOR[model], alpha=0.55, zorder=2)

        # markers are obstacles for every label placed below
        lo_x, hi_x = ax.get_xlim()
        lo_y, hi_y = ax.get_ylim()
        ax._label_boxes = []
        for model in MODELS:
            for px, py in zip(*points[model]):
                fx = (px - lo_x) / (hi_x - lo_x)
                fy = (py - lo_y) / (hi_y - lo_y)
                ax._label_boxes.append((fx - 0.017, fy - 0.020, fx + 0.017, fy + 0.020))

        # correlation values sit above the panel, out of the data area, one line per
        # model in that model's colour (HERMES on top, matching the legend order)
        # laid out as two columns (Spearman | Pearson), one row per model
        col_x = [0.0, 0.53]
        for i_col, header in enumerate(['Spearman', 'Pearson']):
            ax.text(col_x[i_col], 1.235, header, transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=FONTSIZE - 1,
                    color='0.35', fontweight='bold', clip_on=False)

        for i_model, model in enumerate(MODELS):
            if model not in fits:
                continue
            row = corr_df.loc[(corr_df['metric'] == metric) & (corr_df['model'] == model)].iloc[0]
            cells = [f"r = {row['spearman_rho']:+.2f},  p = {row['spearman_p']:.2f}",
                     f"r = {row['pearson_r']:+.2f},  p = {row['pearson_p']:.2f}"]
            for i_col, cell in enumerate(cells):
                ax.text(col_x[i_col], 1.145 - 0.082 * i_model, cell, transform=ax.transAxes,
                        ha='left', va='bottom', fontsize=FONTSIZE - 2,
                        color=MODEL_TO_COLOR[model], clip_on=False)

        # antigen labels last, so they dodge the markers
        for model in MODELS:
            _declutter_labels(ax, points[model][0], points[model][1],
                              [ANTIGEN_TO_PRETTY_NAME[a] for a in ANTIGENS],
                              color='0.3', fontsize=FONTSIZE - 6)

        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel('% similarity to own pre-training data', fontsize=FONTSIZE + 2)
        ax.set_ylabel(metric_label, fontsize=FONTSIZE + 3)
        ax.tick_params(axis='both', labelsize=FONTSIZE)
        ax.grid(ls='--', alpha=0.35)
        ax.set_axisbelow(True)
        for side_spine in ['top', 'right']:
            ax.spines[side_spine].set_visible(False)

    handles = [Patch(facecolor=MODEL_TO_COLOR[m], label=MODEL_TO_PRETTY_NAME[m]) for m in MODELS]
    fig.legend(handles=handles, loc='lower center', ncol=len(MODELS), frameon=False,
               fontsize=FONTSIZE + 2, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.6, handletextpad=0.6, columnspacing=3.0)

    fig.savefig(f'{filename}.png', dpi=250)
    fig.savefig(f'{filename}.pdf')
    plt.close(fig)


# ============================================================
# Augmented version of the similarity table, with recall values
# ============================================================

def make_augmented_table(df, csv_filename, tex_filename):
    '''The original antigen-vs-training-data similarity table, augmented with the
    0-1 recall of the model trained on each of those two datasets.'''

    rows = []
    for antigen in ANTIGENS:
        row = {'antigen': ANTIGEN_TO_PRETTY_NAME[antigen],
               'query length': SIMILARITY_TABLE[antigen]['query_length']}
        n_muts = None
        for model in MODELS:
            sub = df.loc[(df['antigen'] == antigen) & (df['model'] == model)].iloc[0]
            ts = MODEL_TO_TRAINING_SET[model]
            n_muts = int(sub['num_mutations'])
            row[f'{ts} hit length'] = int(sub['hit_length'])
            row[f'{ts} % similarity'] = sub['perc_similarity']
            for metric, _ in RECALL_METRICS:
                row[f'{ts} {metric}'] = sub[metric]
                row[f'{ts} {metric} counts'] = f"{int(sub[f'num_{metric}'])}/{n_muts}"
        row['num mutations'] = n_muts
        rows.append(row)

    table_df = pd.DataFrame(rows)
    # put the mutation count right after query length
    cols = list(table_df.columns)
    cols.insert(2, cols.pop(cols.index('num mutations')))
    table_df = table_df[cols]
    table_df.to_csv(csv_filename, index=False)

    # ---------------- LaTeX ----------------
    ts_hermes = MODEL_TO_TRAINING_SET[HERMES_AMORTIZED]
    ts_mpnn = MODEL_TO_TRAINING_SET[PROTEINMPNN]

    latex = []
    latex.append(r'\begin{table}[t]')
    latex.append(r'    \centering')
    latex.append(r'    \resizebox{\textwidth}{!}{')
    latex.append(r'        \begin{tabular}{l c c | c c c c c | c c c c c}')
    latex.append(r'            \toprule')
    latex.append(r'            \multirow{3}{*}{antigen} &'
                 r' \multirow{3}{*}{\makecell{query\\length}} &'
                 r' \multirow{3}{*}{\makecell{\# stabilizing\\mutations}} &')
    latex.append(r'            \multicolumn{5}{c|}{' + ts_hermes + r'} &'
                 r' \multicolumn{5}{c}{' + ts_mpnn + r'} \\')
    latex.append(r'            \cmidrule(lr){4-8} \cmidrule(lr){9-13}')
    latex.append(r'            & & & \multicolumn{2}{c}{similarity} &'
                 r' \multicolumn{3}{c|}{HERMES-{\em amortized} recall} &'
                 r' \multicolumn{2}{c}{similarity} &'
                 r' \multicolumn{3}{c}{ProteinMPNN recall} \\')
    latex.append(r'            \cmidrule(lr){4-5} \cmidrule(lr){6-8}'
                 r' \cmidrule(lr){9-10} \cmidrule(lr){11-13}')
    latex.append(r'            & & & \makecell{hit\\length} & \makecell{\%\\similarity} &'
                 r' @3 & @6 & all &'
                 r' \makecell{hit\\length} & \makecell{\%\\similarity} &'
                 r' @3 & @6 & all \\')
    latex.append(r'            \midrule')

    for _, row in table_df.iterrows():
        cells = [str(row['antigen']), str(int(row['query length'])), str(int(row['num mutations']))]
        for ts in [ts_hermes, ts_mpnn]:
            cells.append(str(int(row[f'{ts} hit length'])))
            cells.append(f"{row[f'{ts} % similarity']:.1f}")
            for metric, _ in RECALL_METRICS:
                cells.append(f"{row[f'{ts} {metric}']:.2f}")
        latex.append('            ' + ' & '.join(cells) + r' \\')

    latex.append(r'            \bottomrule')
    latex.append(r'        \end{tabular}')
    latex.append(r'    }')
    latex.append(r'    \caption{Sequence similarity of each antigen to the training data of '
                 r'HERMES-{\em amortized} (' + ts_hermes + r') and of ProteinMPNN, alongside each '
                 r"model's recall of the experimentally-verified pre-fusion stabilizing mutations "
                 r'for that antigen. Recall is reported in the $[0, 1]$ scale; @3 and @6 require the '
                 r'mutant residue to be ranked within the top 3 and top 6 respectively, and all three '
                 r'recall variants additionally require the mutant to outrank the wild-type residue.}')
    latex.append(r'    \label{tab:antigen_similarity_and_recall}')
    latex.append(r'\end{table}')

    latex_str = '\n'.join(latex) + '\n'
    with open(tex_filename, 'w') as f:
        f.write(latex_str)

    return table_df, latex_str


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':

    os.makedirs(OUT_DIR, exist_ok=True)

    df, df_pooled = build_recall_table()
    corr_df = compute_correlations(df)

    cols = ['antigen_pretty', 'model_pretty', 'training_set', 'num_mutations',
            'perc_similarity', 'coverage',
            'recall@3', 'recall@6', 'recall']
    print('\n=== Per-antigen recall (0-1) ===')
    print(df[cols].to_string(index=False,
                             formatters={'perc_similarity': '{:.1f}'.format,
                                         'coverage': '{:.2f}'.format,
                                         'recall@3': '{:.3f}'.format,
                                         'recall@6': '{:.3f}'.format,
                                         'recall': '{:.3f}'.format}))

    print('\n=== Pooled over antigens ===')
    print(df_pooled[['antigen_pretty', 'model_pretty', 'num_mutations',
                     'recall@3', 'recall@6', 'recall']].to_string(
        index=False, formatters={'recall@3': '{:.3f}'.format,
                                 'recall@6': '{:.3f}'.format,
                                 'recall': '{:.3f}'.format}))

    print('\n=== Similarity-to-training vs. recall correlations ===')
    print(corr_df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    df.to_csv('recall_per_antigen_vs_training_similarity.csv', index=False)
    df_pooled.to_csv('recall_pooled_over_antigens.csv', index=False)
    corr_df.to_csv('recall_vs_training_similarity_correlations.csv', index=False)

    table_df, _ = make_augmented_table(df,
                                       'antigen_similarity_and_recall_table.csv',
                                       'antigen_similarity_and_recall_table.tex')
    print('\n=== Similarity table augmented with recall ===')
    print(table_df.to_string(index=False))

    make_figure(df, corr_df, f'{OUT_DIR}/recall_vs_training_similarity')
    print(f'\nWrote {OUT_DIR}/recall_vs_training_similarity.png / .pdf')
    print('Wrote antigen_similarity_and_recall_table.csv / .tex')
