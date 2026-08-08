"""Repeat-to-repeat reproducibility of the pooled T2837 metrics, as a function of
both the **ensemble size** and the **number of mutations** used to estimate the
metric.

T2837 analogue of the megascale
``plot_subsample_size_variance_ensemble_ablation.py``.  Megascale has ~28
structures of ~1000 mutations each, so there the distribution was taken *across
structures*.  T2837 instead has a handful of datasets with very uneven sizes
(t2226=1694, s669=648, ssym=339, myoglobin=113, p53=42) and tiny per-pdb counts,
so here we **pool all T2837 mutations into a single set** and sub-sample from it.

For a fixed model and ensemble size, every mutation was scored
``N_ENSEMBLE_REPEATS`` times.  For each subsample size (``SUBSAMPLE_SIZES``) we
draw ``N_SUBSAMPLE_REPEATS`` random subsets of mutations from the pool; for every
subset we compute the metric on each ensemble repeat and take the **std across
the ensemble repeats** (the reproducibility measure).  The distribution of those
stds across the random subsets is one violin.  The x-axis is the ensemble size;
at each ensemble size we draw ``N = len(SUBSAMPLE_SIZES)`` side-by-side violins,
one per subsample size.  The ``"all"`` size uses every mutation (a single subset)
and so collapses to a single point -- the pooled per-ensemble-size std.

Reads the raw per-mutation CSVs directly (sub-sampling needs the individual
(prediction, target) pairs aligned across repeats).  Metrics and their
definitions match correlations_ensemble_ablation.py / the overall plot.

One figure per model, one panel per metric, grid laid out max 4 per column.
"""

import os
import re
import sys
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch

## for compatibility with illustrator
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

try:
    import make_radial_plots_stratified_by_similarity_to_training as M
    MODEL_TO_PRETTY_NAME = M.MODEL_TO_PRETTY_NAME
except Exception:
    MODEL_TO_PRETTY_NAME = {}

RESULTS_DIR = 'results_ensemble_ablation'
ENSEMBLE_SIZES = list(range(1, 10))

# Number of random mutation subsets drawn per (ensemble size, size). This is the
# "30 repeats per size" -- change it freely.
N_SUBSAMPLE_REPEATS = 30

# Mutation-subsample sizes (N = len(...)); the 'all' sentinel uses every mutation
# in the pool (a single subset -> a single point).
SUBSAMPLE_SIZES = [40, 100, 200, 400, 'all']

# Experimental score <= this is "stabilizing" (positive class); a prediction >= 0
# is predicted-stabilizing -- matching correlations_ensemble_ablation.py.
STABILIZING_THRESHOLD = 0.0
PRED_STABILIZING_THRESHOLD = 0.0

MIN_ENSEMBLE_REPEATS = 2     # need >=2 repeats to take a std across repeats
MAX_PANELS_PER_COL = 4
RNG_SEED = 0

TARGET_COLUMN = 'score'
PRED_COLUMN = 'log_proba_mt__minus__log_proba_wt'
# Columns that uniquely identify a mutation (for aligning predictions across repeats).
KEY_COLUMNS = ['dataset', 'pdbid', 'chainid', 'position', 'wtAA', 'mutAA']

# {model}-...-ensemble_size=E-repeat=R.csv  (but NOT the *_correlations.json)
_CSV_RE = re.compile(r'ensemble_size=(\d+)-repeat=(\d+)\.csv$')

# Metrics computed on each subsample: key -> display name. Same set/order as the
# overall- and per-dataset-variance plots.
METRICS = [
    ('pearson', 'Pearson r'),
    ('spearman', 'Spearman r'),
    ('accuracy', 'Accuracy'),
    ('auroc', 'AUROC'),
    ('precision', 'Precision'),
    ('recall', 'Recall'),
    ('f1_score', 'F1-score'),
]


# --------------------------------------------------------------------------- #
# Vectorised metrics: given targets t (k,) and a (k, R) matrix of predictions
# (R = number of ensemble repeats), return one value per column for every metric.
# --------------------------------------------------------------------------- #
def _pearson_vec(t, P):
    tc = t - t.mean()
    Pc = P - P.mean(axis=0, keepdims=True)
    denom = np.sqrt((tc ** 2).sum()) * np.sqrt((Pc ** 2).sum(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (tc @ Pc) / denom
    return r


def compute_all_metrics(t, P):
    """Return {metric_key: array (R,)} for the subsample (t (k,), P (k, R))."""
    from scipy.stats import rankdata

    k = t.shape[0]
    R = P.shape[1]
    out = {}

    # Pearson.
    out['pearson'] = _pearson_vec(t, P)

    # Spearman = Pearson on ranks; reuse prediction ranks for AUROC below.
    Pr = rankdata(P, axis=0)
    out['spearman'] = _pearson_vec(rankdata(t), Pr)

    # Binary truth / prediction (positive class = "stabilizing").
    y = t <= STABILIZING_THRESHOLD
    pred = P >= PRED_STABILIZING_THRESHOLD
    n_pos = int(y.sum())
    n_neg = k - n_pos

    # AUROC via the Mann-Whitney rank statistic (== roc_auc_score).
    if n_pos == 0 or n_neg == 0:
        out['auroc'] = np.full(R, np.nan)
    else:
        sum_pos_ranks = (Pr * y[:, None]).sum(axis=0)
        out['auroc'] = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Classification metrics, vectorised across the R repeat columns.
    yt = y[:, None]
    tp = (yt & pred).sum(axis=0).astype(float)
    fp = (~yt & pred).sum(axis=0).astype(float)
    fn = (yt & ~pred).sum(axis=0).astype(float)
    tn = (~yt & ~pred).sum(axis=0).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    out['precision'] = precision
    out['recall'] = recall
    out['f1_score'] = f1
    out['accuracy'] = (tp + tn) / k
    return out


def _std_over_repeats(vals):
    """Std across ensemble repeats, ignoring non-finite entries."""
    finite = vals[np.isfinite(vals)]
    if finite.size < MIN_ENSEMBLE_REPEATS:
        return np.nan
    return float(np.std(finite, ddof=1))


# --------------------------------------------------------------------------- #
# Data loading: pool all T2837 mutations, with predictions aligned across repeats.
# --------------------------------------------------------------------------- #
def load_aligned_pool(model_dir, ensemble_size):
    """Return (targets (n,), preds (n, R)) for the whole pooled set.

    Predictions are aligned across repeats by KEY_COLUMNS; rows with a non-finite
    target / prediction (in any repeat) are dropped.
    """
    paths = []
    for path in glob.glob(os.path.join(model_dir, '*.csv')):
        m = _CSV_RE.search(os.path.basename(path))
        if m is None or int(m.group(1)) != ensemble_size:
            continue
        paths.append((int(m.group(2)), path))
    paths.sort()
    if len(paths) < MIN_ENSEMBLE_REPEATS:
        return None

    usecols = KEY_COLUMNS + [TARGET_COLUMN, PRED_COLUMN]
    base = pd.read_csv(paths[0][1], usecols=usecols).set_index(KEY_COLUMNS)
    base = base[~base.index.duplicated(keep='first')].sort_index()
    idx = base.index

    n_rep = len(paths)
    preds = np.full((len(idx), n_rep), np.nan)
    preds[:, 0] = base[PRED_COLUMN].values
    targets = base[TARGET_COLUMN].values.astype(float)

    for r, (_, path) in enumerate(paths[1:], start=1):
        df = pd.read_csv(path, usecols=KEY_COLUMNS + [PRED_COLUMN]).set_index(KEY_COLUMNS)
        df = df[~df.index.duplicated(keep='first')]
        preds[:, r] = df[PRED_COLUMN].reindex(idx).values

    keep = np.isfinite(targets) & np.all(np.isfinite(preds), axis=1)
    return targets[keep], preds[keep]


# --------------------------------------------------------------------------- #
# Core computation: per metric / (ensemble size, subsample size), the distribution
# (across random subsets) of the repeat-to-repeat std.
# --------------------------------------------------------------------------- #
def compute_distributions(model_dir):
    """Return {metric_key: {ensemble_size: {size_label: np.array of stds}}}."""
    metric_keys = [k for k, _ in METRICS]
    out = {k: {} for k in metric_keys}
    for ensemble_size in ENSEMBLE_SIZES:
        loaded = load_aligned_pool(model_dir, ensemble_size)
        if loaded is None:
            continue
        targets, preds = loaded
        n = targets.shape[0]
        per_size = {k: {_size_label(s): np.empty(0) for s in SUBSAMPLE_SIZES}
                    for k in metric_keys}
        for s in SUBSAMPLE_SIZES:
            label = _size_label(s)
            rng = np.random.default_rng(
                abs(hash((ensemble_size, str(s)))) % (2 ** 32) + RNG_SEED)
            idx_sets = _subsample_index_sets(n, s, rng)
            stds = {k: [] for k in metric_keys}
            for idx in idx_sets:
                vals = compute_all_metrics(targets[idx], preds[idx])
                for k in metric_keys:
                    stds[k].append(_std_over_repeats(np.asarray(vals[k], dtype=float)))
            for k in metric_keys:
                arr = np.asarray(stds[k], dtype=float)
                per_size[k][label] = arr[np.isfinite(arr)]
        for k in metric_keys:
            out[k][ensemble_size] = per_size[k]
    return out


def _subsample_index_sets(n, size, rng):
    """Index sets for the random subsets; a single full set when size >= n/'all'."""
    if size == 'all' or size >= n:
        return [np.arange(n)]                 # no subsampling -> single draw
    return [rng.choice(n, size=size, replace=False)
            for _ in range(N_SUBSAMPLE_REPEATS)]


def _size_label(size):
    return 'all' if size == 'all' else str(size)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _violin_panel(ax, dist, title, fontsize=13, show_xlabel=True,
                  show_ylabel=True, show_legend=True):
    ens_sizes = [s for s in ENSEMBLE_SIZES if s in dist]
    labels = [_size_label(s) for s in SUBSAMPLE_SIZES]
    n_sub = len(labels)
    cmap = plt.get_cmap('viridis')
    colors = [cmap(0.12 + 0.76 * i / max(n_sub - 1, 1)) for i in range(n_sub)]

    group_width = 0.82
    step = group_width / n_sub
    vwidth = step * 0.9

    has_any = False
    median_tracks = {lab: ([], []) for lab in labels}  # label -> (x, median)
    for p, ens in enumerate(ens_sizes):
        for i, lab in enumerate(labels):
            data = dist[ens].get(lab, np.empty(0))
            data = data[np.isfinite(data)]
            if data.size == 0:
                continue
            has_any = True
            pos = p + (i - (n_sub - 1) / 2.0) * step
            if data.size >= 2:
                parts = ax.violinplot([data], positions=[pos], widths=vwidth,
                                      showextrema=False)
                for body in parts['bodies']:
                    body.set_facecolor(colors[i])
                    body.set_edgecolor('black')
                    body.set_alpha(0.7)
                q1, q3 = np.percentile(data, [25, 75])
                ax.vlines(pos, q1, q3, color='black', lw=2.5, alpha=0.6)
            else:
                # single value (e.g. the 'all' size): draw a marker instead.
                ax.plot(pos, data[0], 'D', color=colors[i], ms=5,
                        markeredgecolor='black', markeredgewidth=0.5, zorder=4)
            median_tracks[lab][0].append(pos)
            median_tracks[lab][1].append(np.median(data))

    if not has_any:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=fontsize)
        return

    for i, lab in enumerate(labels):
        xs, ys = median_tracks[lab]
        if xs:
            ax.plot(xs, ys, '-o', color=colors[i], ms=3, lw=1.2, zorder=5,
                    markeredgecolor='black', markeredgewidth=0.4)

    ax.set_yscale('log')
    ax.set_xticks(range(len(ens_sizes)))
    ax.set_xticklabels([str(s) for s in ens_sizes], fontsize=fontsize - 3)
    if show_xlabel:
        ax.set_xlabel('Ensemble size', fontsize=fontsize)
    if show_ylabel:
        ax.set_ylabel('Std across repeats (per subsample)', fontsize=fontsize - 1)
    ax.set_title(title, fontsize=fontsize, fontweight='bold')
    ax.grid(axis='y', which='both', ls=':', alpha=0.4)
    if show_legend:
        handles = [Patch(facecolor=colors[i], edgecolor='black', alpha=0.7,
                         label=lab) for i, lab in enumerate(labels)]
        ax.legend(handles=handles, fontsize=fontsize - 4, loc='upper right',
                  title='# mutations', title_fontsize=fontsize - 4, ncol=2)


def _grid(n, max_per_col=MAX_PANELS_PER_COL):
    ncols = int(np.ceil(n / max_per_col))
    nrows = int(np.ceil(n / ncols))
    return nrows, ncols


if __name__ == '__main__':
    outdir = 'plots'
    os.makedirs(outdir, exist_ok=True)
    fontsize = 14

    model_dirs = sorted(
        d for d in glob.glob(os.path.join(RESULTS_DIR, '*')) if os.path.isdir(d)
    )

    for model_dir in model_dirs:
        model = os.path.basename(model_dir)

        dist_by_metric = compute_distributions(model_dir)
        if not any(dist_by_metric[k] for k, _ in METRICS):
            print(f"Skipping {model}: no usable per-mutation CSVs found.",
                  file=sys.stderr)
            continue

        n = len(METRICS)
        nrows, ncols = _grid(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=(8.6 * ncols, 4.3 * nrows),
                                 squeeze=False)
        axes_flat = axes.ravel()

        for idx, (key, disp) in enumerate(METRICS):
            ax = axes_flat[idx]
            show_x = (idx + ncols >= n)   # bottom-most panel in its column
            show_y = (idx % ncols == 0)   # left-most column
            _violin_panel(ax, dist_by_metric[key], disp, fontsize=fontsize,
                          show_xlabel=show_x, show_ylabel=show_y,
                          show_legend=(idx == 0))
        for j in range(n, nrows * ncols):
            axes_flat[j].axis('off')

        fig.suptitle(MODEL_TO_PRETTY_NAME.get(model, model),
                     fontsize=fontsize + 4, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        fname = f"subsample_size_std_ensemble_ablation_{model}"
        fig.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf "
              f"({n} metrics, {nrows}x{ncols} grid)", file=sys.stderr)
