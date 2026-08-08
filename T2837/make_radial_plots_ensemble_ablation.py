"""Radial plots of metrics vs. ensemble size for the ensemble-ablation runs.

For each model under ``results_ensemble_ablation/`` we draw a single radar /
spider plot (one polar Axes) overlaying one trace per ensemble size.  Each run
was repeated 20 times per ensemble size; for every metric we plot the **mean
across repeats** as the line and a shaded band covering the **5th-95th
percentile across repeats** as the confidence interval.

Ensemble sizes are coloured with an increasing colourmap (viridis by default),
sampled away from its near-white end so every trace stays readable on a white
background.  Smaller ensemble sizes are darker, larger sizes lighter, and a
colourbar encodes the mapping.

Data layout (mirrors the rest of this directory)::

    results_ensemble_ablation/<model>/
        T2837_ddg_experimental-<model>-use_mt_structure=0-ensemble_size=<E>-repeat=<R>_correlations.json

Each JSON has an ``"overall"`` block holding the scalar metrics we plot.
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

## for compatibility with illustrator
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

# Reuse metric definitions / display names / pretty model names.
import make_radial_plots_stratified_by_similarity_to_training as M

PLOT_METRICS = M.PLOT_METRICS
METRIC_KEY_TO_DISPLAY = M.METRIC_KEY_TO_DISPLAY
_extract_metric = M._extract_metric
MODEL_TO_PRETTY_NAME = M.MODEL_TO_PRETTY_NAME

RESULTS_DIR = 'results_ensemble_ablation'
TOP_LEVEL_KEY = 'overall'

# Colourmap sampling window: keep away from the near-white high end of viridis
# so even the largest-ensemble trace stays visible on white.
_CMAP_NAME = 'viridis'
_CLO, _CHI = 0.12, 0.82

# CI-band opacity for the darkest (smallest-ensemble) trace; lighter traces get
# proportionally more alpha so their bands remain visible.
_ALPHA_CI = 0.15

_FNAME_RE = re.compile(r'ensemble_size=(\d+)-repeat=(\d+)_correlations\.json$')


def _display_to_json_key(metric_display: str) -> str:
    """Reverse-map a display metric name (e.g. 'pearsonr') to its JSON key."""
    for jk, disp in METRIC_KEY_TO_DISPLAY.items():
        if disp == metric_display:
            return jk
    raise KeyError(f"Metric '{metric_display}' not found in METRIC_KEY_TO_DISPLAY")


def collect_results(model_dir: str) -> dict[int, list[dict]]:
    """Return {ensemble_size: [overall-metric-dict per repeat]} for one model.

    Only ``_correlations.json`` files are read; their ``"overall"`` block is
    kept.  Files lacking the expected key are skipped with a warning.
    """
    by_size: dict[int, list[dict]] = defaultdict(list)
    for path in glob.glob(os.path.join(model_dir, '*_correlations.json')):
        m = _FNAME_RE.search(os.path.basename(path))
        if m is None:
            continue
        ensemble_size = int(m.group(1))
        with open(path) as fh:
            data = json.load(fh)
        if TOP_LEVEL_KEY not in data:
            print(f"  WARN: '{TOP_LEVEL_KEY}' missing in {path}", file=sys.stderr)
            continue
        by_size[ensemble_size].append(data[TOP_LEVEL_KEY])
    return by_size


def _metric_stats(overall_dicts: list[dict]):
    """Return (mean, lo5, hi95) arrays over PLOT_METRICS, aggregated over repeats."""
    means, los, his = [], [], []
    for metric in PLOT_METRICS:
        json_key = _display_to_json_key(metric)
        # abs() applied per repeat, matching the rest of the radial-plot machinery.
        vals = np.array([_extract_metric(d[json_key]) for d in overall_dicts], dtype=float)
        means.append(np.nanmean(vals))
        los.append(np.nanpercentile(vals, 5))
        his.append(np.nanpercentile(vals, 95))
    return np.array(means), np.array(los), np.array(his)


def radial_plot_ensemble_ablation(ax, by_size: dict[int, list[dict]],
                                  fontsize: int = 14, show_values: bool = True):
    """Draw the per-model ensemble-ablation radar plot onto polar Axes ``ax``."""
    sizes = sorted(by_size.keys())
    n_sizes = len(sizes)

    # --- colour mapping (smallest size -> dark, largest -> light) ----------
    cmap = plt.get_cmap(_CMAP_NAME)
    def _color(i):
        return cmap(_CLO + (_CHI - _CLO) * i / max(n_sizes - 1, 1))

    # --- angular layout (matches make_radial_plots_stratified_*) ------------
    metrics = PLOT_METRICS
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles += angles[1] / 2          # offset so first axis isn't at 12-o'clock
    angles_closed = np.concatenate([angles, [angles[0]]])

    # track the outermost mean per metric for value annotation
    best_val = np.full(num_metrics, -np.inf)
    best_color = [None] * num_metrics

    for i, size in enumerate(sizes):
        mean, lo, hi = _metric_stats(by_size[size])
        color = _color(i)

        mean_closed = np.concatenate([mean, [mean[0]]])
        lo_closed = np.concatenate([lo, [lo[0]]])
        hi_closed = np.concatenate([hi, [hi[0]]])

        # --- 5-95 CI band: trace hi forward then lo backward ----------------
        band_angles = np.concatenate([angles_closed, angles_closed[::-1]])
        band_radii = np.concatenate([hi_closed, lo_closed[::-1]])
        alpha_this = _ALPHA_CI * (1.0 + i / max(n_sizes - 1, 1))
        ax.fill(band_angles, band_radii, color=color, alpha=alpha_this, linewidth=0)

        ax.plot(angles_closed, mean_closed, marker='o', ms=6, color=color,
                linewidth=2.0, alpha=0.9)

        improved = mean > best_val
        best_val = np.where(improved, mean, best_val)
        for j in range(num_metrics):
            if improved[j]:
                best_color[j] = color

    # --- annotate best (outermost) mean per metric --------------------------
    if show_values:
        for j in range(num_metrics):
            ax.text(angles[j], best_val[j] + 0.12, f"{best_val[j]:.2f}",
                    ha="center", va="center", fontsize=fontsize - 3,
                    color=best_color[j])

    # --- axis formatting ----------------------------------------------------
    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=fontsize)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])
    for label, angle in zip(ax.get_xticklabels(), angles):
        deg = np.degrees(angle)
        label.set_rotation(deg)
        label.set_rotation_mode("anchor")
        label.set_horizontalalignment("left" if (deg <= 90 or deg >= 270) else "right")

    return sizes


def _add_colorbar(fig, sizes):
    """Discrete-ish colourbar mapping ensemble size -> colour.

    Drawn in its own far-right axes so it never overlaps the polar tick labels.
    """
    cmap = plt.get_cmap(_CMAP_NAME)
    n = len(sizes)
    # Build a truncated colormap over [_CLO, _CHI] so the bar matches the traces.
    trunc = mpl.colors.LinearSegmentedColormap.from_list(
        'trunc', [cmap(_CLO + (_CHI - _CLO) * i / max(n - 1, 1)) for i in range(n)], N=n,
    )
    norm = Normalize(vmin=min(sizes) - 0.5, vmax=max(sizes) + 0.5)
    sm = ScalarMappable(norm=norm, cmap=trunc)
    sm.set_array([])
    cax = fig.add_axes([0.92, 0.28, 0.03, 0.45])  # [left, bottom, w, h]
    cbar = fig.colorbar(sm, cax=cax, ticks=sizes)
    cbar.set_label('Ensemble size', fontsize=14)
    cbar.ax.set_yticklabels([str(s) for s in sizes])
    return cbar


if __name__ == "__main__":

    outdir = 'plots'
    os.makedirs(outdir, exist_ok=True)
    fontsize = 16

    model_dirs = sorted(
        d for d in glob.glob(os.path.join(RESULTS_DIR, '*'))
        if os.path.isdir(d)
    )

    for model_dir in model_dirs:
        model = os.path.basename(model_dir)
        by_size = collect_results(model_dir)
        if not by_size:
            print(f"Skipping {model}: no *_correlations.json with '{TOP_LEVEL_KEY}' found.",
                  file=sys.stderr)
            continue

        n_repeats = {s: len(v) for s, v in sorted(by_size.items())}
        print(f"{model}: ensemble sizes {sorted(by_size)} "
              f"(repeats per size: {n_repeats})", file=sys.stderr)

        fig, ax = plt.subplots(figsize=(8, 7), subplot_kw=dict(polar=True))
        fig.subplots_adjust(left=0.08, right=0.82, top=0.85, bottom=0.12)
        sizes = radial_plot_ensemble_ablation(ax, by_size, fontsize=fontsize)
        _add_colorbar(fig, sizes)

        ax.set_title(MODEL_TO_PRETTY_NAME.get(model, model),
                     fontsize=fontsize + 2, pad=30, fontweight="bold")
        fig.suptitle("Mean +/- 5-95 percentile over 20 repeats",
                     fontsize=fontsize - 2, y=0.04)

        fname = f"ensemble_ablation_radial_{model}"
        plt.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf", file=sys.stderr)
