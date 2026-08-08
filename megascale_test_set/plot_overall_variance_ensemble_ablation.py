"""Standard deviation of the *overall* (pooled) metrics as a function of
ensemble size.

Companion to ``plot_per_structure_variance_ensemble_ablation.py``.  Instead of a
per-structure distribution, each repeat yields a single pooled value per metric
(stored under the ``"overall"`` block written by
``correlations_ensemble_ablation.py``).  For each ensemble size we take the
**standard deviation of that overall metric across the 20 repeats** -- a single
number per ensemble size, so we plot points (joined by a line) rather than
violins.

One figure per model, one panel per metric, laid out in a grid (max 4 per
column).
"""

import os
import re
import sys
import glob
import json
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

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
OVERALL_KEY = 'overall'
ENSEMBLE_SIZES = list(range(1, 10))
MAX_PANELS_PER_COL = 4

_FNAME_RE = re.compile(r'ensemble_size=(\d+)-repeat=(\d+)_correlations\.json$')

# Scalar performance metrics in the overall block: JSON key -> display name.
# (Counts and the threshold-sweep precision/recall variants are excluded.)
METRICS = [
    ('pearson', 'Pearson r'),
    ('spearman', 'Spearman r'),
    ('accuracy', 'Accuracy'),
    ('auroc', 'AUROC'),
    ('precision', 'Precision'),
    ('recall', 'Recall'),
    ('f1_score', 'F1-score'),
]


def _scalar(value):
    """Correlations are stored as [r, pval]; pull the leading scalar."""
    if isinstance(value, (list, tuple)):
        return float(value[0])
    return float(value)


def collect_overall(model_dir: str):
    """Return {ensemble_size: {metric: [val per repeat]}} for one model."""
    by_size = defaultdict(lambda: {k: [] for k, _ in METRICS})
    for path in glob.glob(os.path.join(model_dir, '*_correlations.json')):
        m = _FNAME_RE.search(os.path.basename(path))
        if m is None:
            continue
        ensemble_size = int(m.group(1))
        with open(path) as fh:
            data = json.load(fh)
        overall = data.get(OVERALL_KEY)
        if overall is None:
            print(f"  WARN: '{OVERALL_KEY}' missing in {path}", file=sys.stderr)
            continue
        for key, _ in METRICS:
            if key in overall:
                by_size[ensemble_size][key].append(_scalar(overall[key]))
    return by_size


def std_curve(by_size, metric_key: str):
    """Return (sizes, stds) -- std of the overall metric across repeats."""
    sizes, stds = [], []
    for size in ENSEMBLE_SIZES:
        if size not in by_size:
            continue
        arr = np.asarray(by_size[size][metric_key], dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            continue
        sizes.append(size)
        stds.append(np.std(arr, ddof=1))
    return sizes, np.asarray(stds, dtype=float)


def _point_panel(ax, sizes, stds, title, fontsize=13, show_xlabel=True, show_ylabel=True):
    if not sizes:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=fontsize)
        return
    cmap = plt.get_cmap('viridis')
    colors = [cmap(0.12 + 0.7 * i / max(len(sizes) - 1, 1)) for i in range(len(sizes))]
    ax.plot(sizes, stds, '-', color='gray', lw=1.4, zorder=1)
    ax.scatter(sizes, stds, c=colors, s=70, edgecolor='black', zorder=2)
    ax.set_yscale('log')
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes], fontsize=fontsize - 3)
    if show_xlabel:
        ax.set_xlabel('Ensemble size', fontsize=fontsize)
    if show_ylabel:
        ax.set_ylabel('Std of overall metric across 20 repeats', fontsize=fontsize - 1)
    ax.set_title(title, fontsize=fontsize, fontweight='bold')
    ax.grid(axis='y', which='both', ls=':', alpha=0.4)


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
        by_size = collect_overall(model_dir)
        if not by_size:
            print(f"Skipping {model}: no '{OVERALL_KEY}' data found.", file=sys.stderr)
            continue

        n = len(METRICS)
        nrows, ncols = _grid(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.0 * nrows),
                                 squeeze=False)
        axes_flat = axes.ravel()

        for idx, (key, disp) in enumerate(METRICS):
            ax = axes_flat[idx]
            sizes, stds = std_curve(by_size, key)
            show_x = (idx + ncols >= n)
            show_y = (idx % ncols == 0)
            _point_panel(ax, sizes, stds, disp, fontsize=fontsize,
                         show_xlabel=show_x, show_ylabel=show_y)
        for j in range(n, nrows * ncols):
            axes_flat[j].axis('off')

        fig.suptitle(MODEL_TO_PRETTY_NAME.get(model, model),
                     fontsize=fontsize + 4, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        fname = f"overall_std_ensemble_ablation_{model}"
        fig.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf "
              f"({n} metrics, {nrows}x{ncols} grid)", file=sys.stderr)
