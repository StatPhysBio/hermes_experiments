"""Low-similarity radial comparison for *both* the Megascale test set and T2837.

This reproduces the "all-models on the low-similarity (remote homolog <40%)
tier shared between casp12 & proteinmpnn" radial plot from
``make_radial_plots_stratified_by_similarity_to_training.py`` and, alongside it,
draws the equivalent plot using the T2837 benchmark data.

The T2837 results live in a sibling directory and follow the exact same
on-disk layout as the Megascale results; the only difference is the CSV file
stem (``T2837_ddg_experimental`` vs ``test_targets``).  We therefore reuse all
of the plotting/styling machinery from the Megascale module and simply swap in
dataset-specific data loaders (by absolute path, so CWD does not matter).
"""

import os
import sys
import json
import csv
import itertools

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

# Reuse all the plotting helpers, colour/marker maps, and tier logic.
import make_radial_plots_stratified_by_similarity_to_training as M


# --------------------------------------------------------------------------- #
# Dataset configuration                                                        #
# --------------------------------------------------------------------------- #
_EXPERIMENTS_DIR = '/gscratch/stf/gvisan01/hermes_inference/hermes_experiments'

DATASETS = [
    {
        'key': 'megascale',
        'root': os.path.join(_EXPERIMENTS_DIR, 'megascale_test_set'),
        'stem': 'test_targets',
        'title': 'Megascale test set',
    },
    {
        'key': 'T2837',
        'root': os.path.join(_EXPERIMENTS_DIR, 'T2837'),
        'stem': 'T2837_ddg_experimental',
        'title': 'T2837',
    },
]


def _df_path_for_model(root: str, stem: str, model: str) -> str:
    """Absolute CSV path for a model, mirroring the per-dataset ``utils.py``.

    The two datasets share identical directory/file conventions; only ``stem``
    (the CSV filename prefix) differs.
    """
    if 'hermes' in model:
        if 'relaxed' in model and 'relaxed_pred' not in model:
            base, suffix = model.split('__')[0], model.split('__')[1]
            directory = os.path.join(root, f'results_{suffix}', base)
            return os.path.join(directory, f'{stem}-{base}-use_mt_structure=1.csv')
        directory = os.path.join(root, 'results', model)
        return os.path.join(directory, f'{stem}-{model}-use_mt_structure=0.csv')
    elif 'proteinmpnn' in model:
        directory = os.path.join(root, 'results', model)
        return os.path.join(directory, f'{stem}-num_seq_per_target=10-use_mt_structure=0.csv')
    raise ValueError(f"Unsupported model for low-similarity plot: {model}")


def _make_loaders(root: str, stem: str):
    """Return (get_json, get_bootstrap) loaders bound to a dataset directory."""

    def get_json(model, stratified=False, stratified_by_similarity=False):
        json_path = _df_path_for_model(root, stem, model).replace(
            '.csv', '_correlations_stratified_by_similarity.json'
        )
        with open(json_path) as f:
            return json.load(f)

    def get_bootstrap(model):
        bootstrap_path = _df_path_for_model(root, stem, model).replace(
            '.csv', '_correlations_stratified_by_similarity__bootstraps.json'
        )
        with open(bootstrap_path) as f:
            return json.load(f)

    return get_json, get_bootstrap


def compute_model_pairwise_pvalues(ds: dict, models: list, top_level_key: str,
                                   alpha: float = 0.05) -> list[dict]:
    """Pairwise bootstrap p-values *between models* on the low-similarity tier.

    Unlike the stratified module (which compares similarity tiers within one
    model), the low-similarity radial plot overlays all models on a single
    tier.  The question of interest is therefore whether two *models* differ
    significantly on a given metric.  For each unordered model pair (A, B) and
    each metric we compute a two-sided bootstrap p-value via
    ``M._bootstrap_pvalue_diff`` from each model's bootstrap samples, then apply
    a single Holm-Bonferroni correction over all model-pair x metric tests in
    this panel (one dataset x top_level_key), matching the multiple-testing
    scope visible in the plot.

    Returns a list of per-row dicts ready to be written to CSV.
    """
    get_json, get_bootstrap = _make_loaders(ds['root'], ds['stem'])
    metrics = M.PLOT_METRICS

    # Resolve the tier actually plotted (lowest similarity), from the point
    # estimates of the first model -- identical convention to the plot.
    ref_data = get_json(models[0], stratified_by_similarity=True)
    tier = M._lowest_similarity_tier(ref_data[top_level_key].keys())

    # Pre-load point estimates and bootstrap samples for every model.
    point_vals: dict = {}   # model -> {metric: value}
    bs_samples: dict = {}   # model -> {metric: [samples]}
    for model in models:
        data = get_json(model, stratified_by_similarity=True)
        tier_metrics = data[top_level_key][tier]
        bs_tier_metrics = get_bootstrap(model)[top_level_key][tier]
        pv, bs = {}, {}
        for m in metrics:
            json_key = next(
                jk for jk, disp in M.METRIC_KEY_TO_DISPLAY.items() if disp == m
            )
            pv[m] = M._extract_metric(tier_metrics[json_key])
            bs[m] = bs_tier_metrics[json_key]
        point_vals[model] = pv
        bs_samples[model] = bs

    # Collect raw p-values across all model-pair x metric tests for one joint
    # Holm-Bonferroni correction.
    rows: list[dict] = []
    raw_pvals: list[float] = []
    for model_a, model_b in itertools.combinations(models, 2):
        for m in metrics:
            raw_p = M._bootstrap_pvalue_diff(bs_samples[model_a][m],
                                             bs_samples[model_b][m])
            raw_pvals.append(raw_p)
            rows.append({
                'dataset': ds['key'],
                'top_level_key': top_level_key,
                'tier': tier,
                'model_A': model_a,
                'model_B': model_b,
                'metric': m,
                'model_A_value': point_vals[model_a][m],
                'model_B_value': point_vals[model_b][m],
                'raw_p': raw_p,
            })

    adj_pvals = M._holm_bonferroni_correction(raw_pvals)
    for row, adj_p in zip(rows, adj_pvals):
        row['adj_p_Holm'] = float(adj_p)
        row['significant'] = bool(float(adj_p) <= alpha)
    return rows


def _write_pvalue_csv(csv_path: str, rows: list[dict]) -> None:
    fieldnames = ['dataset', 'top_level_key', 'tier', 'model_A', 'model_B',
                  'metric', 'model_A_value', 'model_B_value',
                  'raw_p', 'adj_p_Holm', 'significant']
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                'model_A_value': f"{row['model_A_value']:.4f}",
                'model_B_value': f"{row['model_B_value']:.4f}",
                'raw_p': f"{row['raw_p']:.4f}",
                'adj_p_Holm': f"{row['adj_p_Holm']:.4f}",
            })
    print(f"  p-values -> {csv_path}", file=sys.stderr)


def _plot_dataset(ax, ds: dict, models: list, top_level_key: str, fontsize: int):
    """Draw the all-models low-similarity radial plot for one dataset onto ``ax``.

    Swaps the data loaders used by the (shared) plotting helpers so they read
    from ``ds``'s directory, then restores them.
    """
    get_json, get_bootstrap = _make_loaders(ds['root'], ds['stem'])

    saved_json = M.get_model_json_results
    saved_bootstrap = M.get_model_bootstrap_results
    M.get_model_json_results = get_json
    M.get_model_bootstrap_results = get_bootstrap
    try:
        M.radial_plot_all_models_for_tier(
            ax, models, top_level_key,
            bootstrap_ci=True, fontsize=fontsize,
        )
        ref_data = get_json(models[0], stratified_by_similarity=True)
        low_tier = M._lowest_similarity_tier(ref_data[top_level_key].keys())
    finally:
        M.get_model_json_results = saved_json
        M.get_model_bootstrap_results = saved_bootstrap

    ax.set_title(ds['title'], fontsize=fontsize + 2, pad=40, fontweight="bold")
    return low_tier


if __name__ == "__main__":

    outdir = 'plots'
    os.makedirs(outdir, exist_ok=True)
    pvalue_outdir = 'pvalues'
    os.makedirs(pvalue_outdir, exist_ok=True)

    db = "casp12_and_proteinmpnn"
    models = [
        'proteinmpnn_v_48_030',
        'hermes_py_050',
        'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
    ]
    fontsize = 18

    for coarse_str in ["_coarse", ""]:

        top_level_key = f"blastp_on_{db}{coarse_str}"

        # --- pairwise-model p-values (CSV only, not drawn on the plot) -------
        for ds in DATASETS:
            rows = compute_model_pairwise_pvalues(ds, models, top_level_key)
            csv_path = os.path.join(
                pvalue_outdir,
                f"pairwise_model_pvalues_{ds['key']}_{top_level_key}.csv",
            )
            _write_pvalue_csv(csv_path, rows)

        # One figure, two polar panels side by side: Megascale | T2837.
        fig, axs = plt.subplots(
            1, len(DATASETS), figsize=(6 * len(DATASETS), 6),
            subplot_kw=dict(polar=True),
        )

        low_tier = None
        for ax, ds in zip(axs, DATASETS):
            low_tier = _plot_dataset(ax, ds, models, top_level_key, fontsize)

        # Shared description as a single suptitle.
        fig.suptitle(
            f"Low similarity to casp12 & proteinmpnn - {low_tier}",
            fontsize=fontsize + 4, fontweight="bold", y=1.01,
        )

        # Single shared legend below the panels, two columns.
        handles = [
            Line2D([0], [0], marker=M.MODEL_TO_MARKER.get(m, 'o'), ms=10,
                   color=M.MODEL_TO_COLOR[m], lw=2,
                   label=M.MODEL_TO_PRETTY_NAME.get(m, m))
            for m in models
        ]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1),
            ncol=2, fontsize=fontsize, frameon=False,
        )

        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fname = f"megascale_and_T2837_all_models_low_similarity_to_{db}{coarse_str}"
        plt.savefig(os.path.join(outdir, f"{fname}.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(outdir, f"{fname}.pdf"), dpi=300, bbox_inches="tight")
        plt.show()
        print(f"Saved {os.path.join(outdir, fname)}.png/.pdf", file=sys.stderr)
