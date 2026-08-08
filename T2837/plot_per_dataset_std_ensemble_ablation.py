"""Per-dataset standard deviation of each metric as a function of ensemble size.

T2837 analogue of the megascale ``plot_per_structure_std_ensemble_ablation`` plot,
but broken down by *dataset* instead of by *structure*.  Each correlations JSON
holds one block per dataset (e.g. ``ssym``, ``s669``, ``myoglobin``, ``p53``,
``t2226``) plus an ``overall`` block.  For a fixed dataset and ensemble size, the
metric was computed for each of the 20 repeats; we take the **standard deviation
across those 20 repeats**.

Because there are only a handful of datasets, we draw one line per dataset
(rather than a violin), so each dataset's std-vs-ensemble-size curve is visible.

One figure, one panel per metric, laid out in a grid (max 4 per column).
Only the ``hermes_py_050`` model is plotted.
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
MODELS = ['hermes_py_050']           # only completed model
OVERALL_KEY = 'overall'
ENSEMBLE_SIZES = list(range(1, 10))
MAX_PANELS_PER_COL = 4

_FNAME_RE = re.compile(r'ensemble_size=(\d+)-repeat=(\d+)_correlations\.json$')

# Metrics to plot, in this order: JSON key -> display name.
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


def collect_per_dataset(model_dir: str):
    """Return {dataset: {metric: {ensemble_size: [val per repeat]}}}."""
    out = defaultdict(lambda: {k: defaultdict(list) for k, _ in METRICS})
    for path in glob.glob(os.path.join(model_dir, '*_correlations.json')):
        m = _FNAME_RE.search(os.path.basename(path))
        if m is None:
            continue
        ensemble_size = int(m.group(1))
        with open(path) as fh:
            data = json.load(fh)
        for dataset, block in data.items():
            if dataset == OVERALL_KEY or not isinstance(block, dict):
                continue
            for key, _ in METRICS:
                if key in block:
                    out[dataset][key][ensemble_size].append(_scalar(block[key]))
    return out


def std_curve(per_metric_by_size):
    """Return (sizes, stds) for one dataset+metric across ensemble sizes."""
    sizes, stds = [], []
    for size in ENSEMBLE_SIZES:
        arr = np.asarray(per_metric_by_size.get(size, []), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            continue
        sizes.append(size)
        stds.append(np.std(arr, ddof=1))
    return sizes, stds


def _grid(n, max_per_col=MAX_PANELS_PER_COL):
    ncols = int(np.ceil(n / max_per_col))
    nrows = int(np.ceil(n / ncols))
    return nrows, ncols


if __name__ == '__main__':
    outdir = 'plots'
    os.makedirs(outdir, exist_ok=True)
    fontsize = 14

    for model in MODELS:
        model_dir = os.path.join(RESULTS_DIR, model)
        if not os.path.isdir(model_dir):
            print(f"Skipping {model}: {model_dir} not found.", file=sys.stderr)
            continue
        by_dataset = collect_per_dataset(model_dir)
        if not by_dataset:
            print(f"Skipping {model}: no per-dataset data found.", file=sys.stderr)
            continue

        datasets = sorted(by_dataset.keys())
        print(f"{model}: datasets {datasets}", file=sys.stderr)
        cmap = plt.get_cmap('tab10')
        ds_color = {d: cmap(i % 10) for i, d in enumerate(datasets)}

        n = len(METRICS)
        nrows, ncols = _grid(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.0 * nrows),
                                 squeeze=False)
        axes_flat = axes.ravel()

        for idx, (key, disp) in enumerate(METRICS):
            ax = axes_flat[idx]
            for dataset in datasets:
                sizes, stds = std_curve(by_dataset[dataset][key])
                if sizes:
                    ax.plot(sizes, stds, '-o', ms=4, lw=1.4, color=ds_color[dataset],
                            label=dataset)
            ax.set_yscale('log')
            ax.set_xticks(ENSEMBLE_SIZES)
            ax.set_xticklabels([str(s) for s in ENSEMBLE_SIZES], fontsize=fontsize - 3)
            if idx + ncols >= n:
                ax.set_xlabel('Ensemble size', fontsize=fontsize)
            if idx % ncols == 0:
                ax.set_ylabel('Std across 20 repeats', fontsize=fontsize - 1)
            ax.set_title(disp, fontsize=fontsize, fontweight='bold')
            ax.grid(axis='y', which='both', ls=':', alpha=0.4)

        # shared dataset legend in the unused grid cell (falls back to first panel)
        handles, labels = axes_flat[0].get_legend_handles_labels()
        if n < nrows * ncols:
            leg_ax = axes_flat[n]
            leg_ax.axis('off')
            leg_ax.legend(handles, labels, loc='center', fontsize=fontsize,
                          title='Dataset', title_fontsize=fontsize + 1)
            for j in range(n + 1, nrows * ncols):
                axes_flat[j].axis('off')
        else:
            axes_flat[0].legend(handles, labels, fontsize=fontsize - 4, title='Dataset')

        fig.suptitle(MODEL_TO_PRETTY_NAME.get(model, model),
                     fontsize=fontsize + 4, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        fname = f"per_dataset_std_ensemble_ablation_{model}"
        fig.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf "
              f"({n} metrics, {nrows}x{ncols} grid, {len(datasets)} datasets)", file=sys.stderr)
