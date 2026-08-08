"""Distribution (across structures) of the per-structure standard deviation in
each metric, as a function of ensemble size.

For a fixed model and ensemble size, every structure was scored ``20`` times
(the repeats).  Each repeat yields a per-structure metric (stored under the
``"per-structure-individual"`` block written by ``correlations_ensemble_ablation.py``).
For every structure we take the **standard deviation of that metric across the 20
repeats** -- this measures how reproducible the structure's metric is at a given
ensemble size.  We then look at the **distribution of those stds across all
structures**, one violin per ensemble size, so the shrinking of repeat-to-repeat
spread with larger ensembles is visible.

One figure per model, one panel per metric (the per-structure block only stores
Pearson / Spearman / AUROC).  Panels are laid out in a grid, max 4 per column.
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
PER_STRUCTURE_KEY = 'per-structure-individual'
ENSEMBLE_SIZES = list(range(1, 10))
N_REPEATS = 20
MIN_REPEAT_FRACTION = 1.0  # a structure must appear in this fraction of repeats
MAX_PANELS_PER_COL = 4

_FNAME_RE = re.compile(r'ensemble_size=(\d+)-repeat=(\d+)_correlations\.json$')

# Metrics available in the per-structure-individual block: JSON key -> display.
METRICS = [
    ('pearson', 'Pearson r'),
    ('spearman', 'Spearman r'),
    ('auroc', 'AUROC'),
]


def _scalar(value):
    """Correlations are stored as [r, pval]; pull the leading scalar."""
    if isinstance(value, (list, tuple)):
        return float(value[0])
    return float(value)


def collect_per_structure(model_dir: str):
    """Return {ensemble_size: {metric: {pdbid: [val per repeat]}}} for one model."""
    by_size = defaultdict(lambda: {k: defaultdict(list) for k, _ in METRICS})
    for path in glob.glob(os.path.join(model_dir, '*_correlations.json')):
        m = _FNAME_RE.search(os.path.basename(path))
        if m is None:
            continue
        ensemble_size = int(m.group(1))
        with open(path) as fh:
            data = json.load(fh)
        per_struct = data.get(PER_STRUCTURE_KEY)
        if per_struct is None:
            print(f"  WARN: '{PER_STRUCTURE_KEY}' missing in {path}", file=sys.stderr)
            continue
        for pdbid, metrics in per_struct.items():
            for key, _ in METRICS:
                if key in metrics:
                    by_size[ensemble_size][key][pdbid].append(_scalar(metrics[key]))
    return by_size


def stds_by_size(by_size, metric_key: str):
    """Return {ensemble_size: np.array of per-structure stds over repeats}."""
    out = {}
    min_n = int(np.ceil(MIN_REPEAT_FRACTION * N_REPEATS))
    for size in ENSEMBLE_SIZES:
        if size not in by_size:
            continue
        per_pdb = by_size[size][metric_key]
        stds = []
        for pdbid, vals in per_pdb.items():
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size >= min_n:
                stds.append(np.std(arr, ddof=1))
        out[size] = np.asarray(stds, dtype=float)
    return out


def _violin_panel(ax, std_by_size, title, fontsize=13, show_xlabel=True, show_ylabel=True):
    sizes = [s for s in ENSEMBLE_SIZES if s in std_by_size and std_by_size[s].size]
    data = [std_by_size[s] for s in sizes]
    if not data:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=fontsize)
        return

    positions = list(range(len(sizes)))
    parts = ax.violinplot(data, positions=positions, widths=0.85, showextrema=False)
    cmap = plt.get_cmap('viridis')
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(cmap(0.12 + 0.7 * i / max(len(sizes) - 1, 1)))
        body.set_edgecolor('black')
        body.set_alpha(0.65)

    medians = [np.median(d) for d in data]
    for i, d in enumerate(data):
        q1, q3 = np.percentile(d, [25, 75])
        ax.vlines(positions[i], q1, q3, color='black', lw=4, alpha=0.6)
    ax.plot(positions, medians, '-o', color='crimson', ms=4, lw=1.3, label='median', zorder=5)

    ax.set_yscale('log')
    ax.set_xticks(positions)
    ax.set_xticklabels([str(s) for s in sizes], fontsize=fontsize - 3)
    if show_xlabel:
        ax.set_xlabel('Ensemble size', fontsize=fontsize)
    if show_ylabel:
        ax.set_ylabel('Per-structure std across 20 repeats', fontsize=fontsize - 1)
    ax.set_title(title, fontsize=fontsize, fontweight='bold')
    ax.grid(axis='y', which='both', ls=':', alpha=0.4)
    ax.legend(fontsize=fontsize - 4, loc='upper right')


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
        by_size = collect_per_structure(model_dir)
        if not by_size:
            print(f"Skipping {model}: no '{PER_STRUCTURE_KEY}' data found.", file=sys.stderr)
            continue

        n = len(METRICS)
        nrows, ncols = _grid(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.3 * nrows),
                                 squeeze=False)
        axes_flat = axes.ravel()

        for idx, (key, disp) in enumerate(METRICS):
            ax = axes_flat[idx]
            show_x = (idx + ncols >= n)   # bottom-most panel in its column
            show_y = (idx % ncols == 0)   # left-most column
            _violin_panel(ax, stds_by_size(by_size, key), disp,
                          fontsize=fontsize, show_xlabel=show_x, show_ylabel=show_y)
        for j in range(n, nrows * ncols):
            axes_flat[j].axis('off')

        fig.suptitle(MODEL_TO_PRETTY_NAME.get(model, model),
                     fontsize=fontsize + 4, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        fname = f"per_structure_std_ensemble_ablation_{model}"
        fig.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf "
              f"({n} metrics, {nrows}x{ncols} grid)", file=sys.stderr)
