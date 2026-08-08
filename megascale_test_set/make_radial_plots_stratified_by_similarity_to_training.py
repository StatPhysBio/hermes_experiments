import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import json

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

from typing import *

from utils import get_model_json_results, get_model_df_and_dir_and_pred_column


# Canonical ordering of similarity tiers from LOWEST to HIGHEST similarity.
# Keys are matched case-insensitively via substring, so this handles slight
# naming variations across different top-level keys in the JSON.
TIER_ORDER = [
    "no detectable homolog",
    "remote homolog",
    "different",
    "twilight zone",
    "medium homolog",
    "close homolog",
]

PLOT_METRICS = ["pearsonr", "spearmanr", "accuracy", "auroc", "precision", "recall", "f1-score"]

# Map from JSON key names to display names
METRIC_KEY_TO_DISPLAY = {
    "spearman": "spearmanr",
    "pearson": "pearsonr",
    "f1_score": "f1-score",
    "recall": "recall",
    "precision": "precision",
    "auroc": "auroc",
    "accuracy": "accuracy",
}


def _sort_tiers(tier_names: list[str]) -> list[str]:
    """Sort tier names from lowest to highest similarity using TIER_ORDER."""
    def _rank(name: str) -> int:
        name_lower = name.lower()
        for i, pattern in enumerate(TIER_ORDER):
            if pattern in name_lower:
                return i
        return len(TIER_ORDER)  # unknown tiers go last
    return sorted(tier_names, key=_rank)


def _extract_metric(value):
    """Extract a scalar metric value. Pearson/Spearman are stored as [r, p]."""
    if isinstance(value, (list, tuple)):
        return abs(value[0])
    return abs(value)


def _bootstrap_percentiles(samples, lo: float = 5.0, hi: float = 95.0):
    """Return (lo_pct, hi_pct) from bootstrap samples, mirroring the abs() used for display.

    NaN samples (e.g. AUROC when only one class is present in a resample) are
    excluded via nanpercentile so they do not corrupt the CI band.
    """
    arr = np.abs(np.asarray(samples, dtype=float))
    return float(np.nanpercentile(arr, lo)), float(np.nanpercentile(arr, hi))


def _bootstrap_pvalue_diff(
    samples_a, samples_b, n_permutations: int = 10_000, seed: int = 42
) -> float:
    """Two-sided bootstrap p-value for H0: metric_A = metric_B.

    samples_a and samples_b are *independent* bootstrap draws, so element-wise
    pairing is arbitrary and under-uses the available information.  Instead, we
    build the difference distribution by drawing n_permutations independent pairs
    (a_i, b_j) with replacement and computing a_i - b_j.  Using n_permutations
    much larger than len(samples_a/b) produces a smoother, more robust estimate.

    p = 2 * min(P(diff <= 0), P(diff >= 0)).
    """
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)
    # Drop NaN samples (e.g. AUROC undefined when only one class present in resample)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 1.0  # too few valid samples to test
    rng = np.random.default_rng(seed)
    diff = (a[rng.integers(0, len(a), n_permutations)]
            - b[rng.integers(0, len(b), n_permutations)])
    p_lo = float(np.mean(diff <= 0))
    p_hi = float(np.mean(diff >= 0))
    return min(2.0 * min(p_lo, p_hi), 1.0)


def _holm_bonferroni_correction(pvalues: list[float]) -> np.ndarray:
    """Holm-Bonferroni correction.  Returns adjusted p-values in input order."""
    n = len(pvalues)
    if n == 0:
        return np.array([])
    arr = np.asarray(pvalues, dtype=float)
    order = np.argsort(arr)
    sorted_p = arr[order]
    # Holm: adjusted[i] = p[i] * (n - i), then step-down (cumulative max from left)
    adjusted = sorted_p * np.arange(n, 0, -1)
    for i in range(1, n):
        adjusted[i] = max(adjusted[i], adjusted[i - 1])
    result = np.empty(n)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def compute_bootstrap_pvalues(
    bootstrap_data: dict,
    top_level_key: str,
    metrics: list[str],
    alpha: float = 0.05,
) -> dict:
    """Compute Holm-Bonferroni-corrected pairwise bootstrap p-values for every tier-pair x metric.

    For each pair of tiers (A, B) and each metric, the test is H0: metric_A = metric_B,
    using the paired difference distribution diff_i = bootstrap_A_i - bootstrap_B_i.
    Holm-Bonferroni correction is applied jointly over all tier-pair x metric tests within a
    single subplot (one top_level_key), matching the multiple-testing scope visible to the user.

    Tiers within each pair are stored in similarity-ascending order (A = lower, B = higher),
    consistent with _sort_tiers.

    Returns:
        {(tier_A, tier_B): {metric: {"raw_p": float, "adj_p": float, "significant": bool}}}
    """
    bs_tier_data = bootstrap_data[top_level_key]
    tiers = _sort_tiers(list(bs_tier_data.keys()))

    keys_order: list[tuple[str, str, str]] = []  # (tier_A, tier_B, metric)
    raw_pvals: list[float] = []

    has_close = any("close homolog" in t.lower() for t in tiers)
    higher_label = "close homolog" if has_close else "medium homolog"

    for i, tier_a in enumerate(tiers):
        for tier_b in tiers[i + 1:]:
            if not ("remote homolog" in tier_a.lower() and higher_label in tier_b.lower()):
                continue
            bs_a = bs_tier_data[tier_a]
            bs_b = bs_tier_data[tier_b]
            for m in metrics:
                json_key = next(
                    (jk for jk, disp in METRIC_KEY_TO_DISPLAY.items() if disp == m), None
                )
                if json_key is None or json_key not in bs_a or json_key not in bs_b:
                    continue
                raw_pvals.append(_bootstrap_pvalue_diff(bs_a[json_key], bs_b[json_key]))
                keys_order.append((tier_a, tier_b, m))

    adj_pvals = _holm_bonferroni_correction(raw_pvals)

    results: dict = {}
    for (tier_a, tier_b, m), raw_p, adj_p in zip(keys_order, raw_pvals, adj_pvals):
        results.setdefault((tier_a, tier_b), {})[m] = {
            "raw_p": raw_p,
            "adj_p": float(adj_p),
            "significant": float(adj_p) <= alpha,
        }
    return results


def _pvalue_tsv_path(model: str, top_level_key: str) -> str:
    _, _, df_path, _ = get_model_df_and_dir_and_pred_column(model)
    return df_path.replace('.csv', f'_pvalues_{top_level_key}.tsv')


def _write_pvalue_tsv(tsv_path: str, pvalue_results: dict, metrics: list[str]) -> None:
    import csv
    os.makedirs(os.path.dirname(tsv_path) or '.', exist_ok=True)
    # Sort pairs so output rows follow similarity-ascending order for both tiers
    sorted_pairs = sorted(pvalue_results.keys(), key=lambda p: (_sort_tiers([p[0], p[1]]).index(p[0]), p[1]))
    with open(tsv_path, 'w', newline='') as fh:
        writer = csv.writer(fh, delimiter='\t')
        writer.writerow(['tier_A', 'tier_B', 'metric', 'raw_p', 'adj_p_Holm', 'significant'])
        for (tier_a, tier_b) in sorted_pairs:
            for m in metrics:
                if m not in pvalue_results[(tier_a, tier_b)]:
                    continue
                r = pvalue_results[(tier_a, tier_b)][m]
                writer.writerow([
                    tier_a, tier_b, m,
                    f"{r['raw_p']:.4f}", f"{r['adj_p']:.4f}", r['significant'],
                ])
    print(f"  p-values → {tsv_path}", file=sys.stderr)


def _load_pvalue_tsv(tsv_path: str) -> dict:
    """Reconstruct the pvalue_results dict from a previously written TSV."""
    import csv
    results: dict = {}
    with open(tsv_path, newline='') as fh:
        for row in csv.DictReader(fh, delimiter='\t'):
            key = (row['tier_A'], row['tier_B'])
            results.setdefault(key, {})[row['metric']] = {
                'raw_p': float(row['raw_p']),
                'adj_p': float(row['adj_p_Holm']),
                'significant': row['significant'] == 'True',
            }
    print(f"  p-values ← {tsv_path} (cached)", file=sys.stderr)
    return results


def get_model_bootstrap_results(model: str) -> dict:
    """Load the bootstrap JSON for a model (stratified by similarity)."""
    _, _, df_path, _ = get_model_df_and_dir_and_pred_column(model)
    bootstrap_path = df_path.replace(
        '.csv', '_correlations_stratified_by_similarity__bootstraps.json'
    )
    with open(bootstrap_path) as f:
        return json.load(f)


def radial_plot_for_key(
    ax: plt.Axes,
    data: dict,
    top_level_key: str,
    metrics: Optional[list[str]] = None,
    cmap_name: str = "viridis",
    linewidth: float = 2.0,
    marker: str = "o",
    markersize: float = 8,
    alpha_border: float = 0.85,
    fontsize: int = 14,
    show_values: bool = True,
    show_legend: bool = False,
    show_title: bool = False,
    bootstrap_data: Optional[dict] = None,
    alpha_ci: float = 0.18,
    pvalue_results: Optional[dict] = None,
    focused_significance_pair: Optional[tuple[str, str]] = None,
):
    """
    Draw a radar / spider plot on a **polar** Axes for one top-level key of
    the benchmark JSON, with one trace per similarity tier coloured by a
    continuous colourmap.

    Parameters
    ----------
    ax : matplotlib polar Axes
        Created e.g. via ``fig.add_subplot(111, polar=True)``.
    data : dict
        The full benchmark dictionary (or the loaded JSON object).
    top_level_key : str
        One of the top-level keys, e.g. ``"blastp_on_casp12"``.
    metrics : list[str] | None
        Which metrics to show.  Defaults to PLOT_METRICS.
    cmap_name : str
        Matplotlib colourmap name.  ``"viridis"`` maps low-similarity → purple
        and high-similarity → yellow.
    show_values : bool
        Annotate the best (outermost) value for each metric.
    show_legend : bool
        Add a legend to the axes.
    bootstrap_data : dict | None
        Bootstrap JSON (same top-level structure as ``data``) whose per-metric
        values are lists of bootstrap samples.  When provided, a shaded band
        covering the 5th–95th percentile is drawn for each tier.
    alpha_ci : float
        Base opacity of the CI band fill for the darkest tier.  Lighter tiers
        (higher index) receive a linearly scaled-up alpha so their bands remain
        visible against a white background.
    pvalue_results : dict | None
        Output of ``compute_bootstrap_pvalues``.  When provided and
        ``show_values`` is True, a ``*`` is appended to the annotation of any
        metric whose best-performing tier has a significant Holm-adjusted p-value.
    focused_significance_pair : tuple[str, str] | None
        When set, the star is based solely on the significance of this specific
        tier pair (matched by substring, case-insensitive) rather than on
        whether the best tier differs from any other tier.  Used for the
        fine-grained similarity stratification where only the "remote homolog"
        vs "close homolog" comparison is of interest.
    """
    if metrics is None:
        metrics = PLOT_METRICS

    tier_data = data[top_level_key]

    tier_names = _sort_tiers(list(tier_data.keys()))  # low → high similarity
    n_tiers = len(tier_names)

    # --- colour mapping (0 = lowest similarity, 1 = highest) ---------------
    # Sample only [0.05, 0.80] of the colormap so the darkest end stays a
    # readable purple and the lightest end lands on teal/green rather than
    # the near-white yellow at viridis(1.0).
    cmap = plt.get_cmap(cmap_name)
    _clo, _chi = 0.05, 0.80
    tier_colors = [
        cmap(_clo + (_chi - _clo) * i / max(n_tiers - 1, 1))
        for i in range(n_tiers)
    ]

    # --- angular layout -----------------------------------------------------
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles += angles[1] / 2          # offset so first axis isn't at 12-o'clock
    angles_closed = np.concatenate([angles, [angles[0]]])

    # --- plot each tier -----------------------------------------------------
    bs_tier_data = bootstrap_data[top_level_key] if bootstrap_data is not None else None

    for idx, tier in enumerate(tier_names):
        tier_metrics = tier_data[tier]
        values = []
        for m in metrics:
            # Reverse-map display name → JSON key
            json_key = None
            for jk, display in METRIC_KEY_TO_DISPLAY.items():
                if display == m:
                    json_key = jk
                    break
            if json_key is None:
                raise KeyError(f"Metric '{m}' not found in METRIC_KEY_TO_DISPLAY")
            values.append(_extract_metric(tier_metrics[json_key]))

        values_closed = values + [values[0]]
        color = tier_colors[idx]

        # --- optional CI band from bootstrap samples ------------------------
        if bs_tier_data is not None and tier in bs_tier_data:
            bs_metrics = bs_tier_data[tier]
            lo_vals, hi_vals = [], []
            for m in metrics:
                json_key = next(jk for jk, disp in METRIC_KEY_TO_DISPLAY.items() if disp == m)
                lo, hi = _bootstrap_percentiles(bs_metrics[json_key])
                lo_vals.append(lo)
                hi_vals.append(hi)
            lo_closed = lo_vals + [lo_vals[0]]
            hi_closed = hi_vals + [hi_vals[0]]
            # Band: trace hi path forward then lo path backward
            band_angles = np.concatenate([angles_closed, angles_closed[::-1]])
            band_radii = np.concatenate([hi_closed, lo_closed[::-1]])
            # Lighter tiers get proportionally more alpha so the band stays visible
            alpha_this_ci = alpha_ci * (1.0 + idx / max(n_tiers - 1, 1))
            ax.fill(band_angles, band_radii, alpha=alpha_this_ci, color=color)

        ax.plot(
            angles_closed, values_closed,
            marker=marker, ms=markersize, color=color,
            linewidth=linewidth, alpha=alpha_border, label=tier,
        )

    # --- annotate best value per metric (outermost across tiers) ------------
    if show_values:
        for j, m in enumerate(metrics):
            best_val = -1
            best_tier_idx = 0
            for idx, tier in enumerate(tier_names):
                tier_metrics = tier_data[tier]
                for jk, display in METRIC_KEY_TO_DISPLAY.items():
                    if display == m:
                        v = _extract_metric(tier_metrics[jk])
                        if v > best_val:
                            best_val = v
                            best_tier_idx = idx
                        break
            best_tier = tier_names[best_tier_idx]
            # Star: significance marker for this metric.
            # Pair keys are stored as (lower-similarity-tier, higher-similarity-tier).
            star = ""
            if pvalue_results is not None:
                if focused_significance_pair is not None:
                    # Restricted mode: star iff the specific pair is significant.
                    fa_sub = focused_significance_pair[0].lower()
                    fb_sub = focused_significance_pair[1].lower()
                    for (ta, tb), metrics_dict in pvalue_results.items():
                        if fa_sub in ta.lower() and fb_sub in tb.lower():
                            if metrics_dict.get(m, {}).get("significant", False):
                                star = "*"
                            break
                else:
                    # Default: star if best tier significantly differs from any other.
                    for other_idx, other_tier in enumerate(tier_names):
                        if other_idx == best_tier_idx:
                            continue
                        pair = (
                            (best_tier, other_tier) if best_tier_idx < other_idx
                            else (other_tier, best_tier)
                        )
                        if pvalue_results.get(pair, {}).get(m, {}).get("significant", False):
                            star = "*"
                            break
            shift = 0.12
            ax.text(
                angles[j], best_val + shift, f"{best_val:.2f}",
                ha="center", va="center", fontsize=fontsize - 2,
                color=tier_colors[best_tier_idx],
            )
            if star:
                ax.text(
                    angles[j], best_val + shift + 0.12, "*",
                    ha="center", va="center", fontsize=fontsize,
                    color="black",
                )

    # --- axis formatting ----------------------------------------------------
    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=fontsize)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])

    # Rotate labels so they read outward
    for label, angle in zip(ax.get_xticklabels(), angles):
        deg = np.degrees(angle)
        label.set_rotation(deg)
        label.set_rotation_mode("anchor")
        label.set_horizontalalignment("left" if (deg <= 90 or deg >= 270) else "right")

    if show_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=fontsize - 3, frameon=False)

    if show_title:
        ax.set_title(top_level_key.replace("_", " ").title(), fontsize=fontsize + 1, pad=24)


MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN (+ Megascale)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50' + '\n+ Megascale',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ $\mathit{Untr.}$ 0.50' + '\n+ Megascale',
}

MODEL_TO_MARKER = {
    'stability_oracle': 'P',
    'thermompnn': 'P',

    'proteinmpnn_v_48_002': 'D',
    'proteinmpnn_v_48_030': 'D',

    'hermes_py_000': 'o',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_000_ft_cdna117k_ddg_st': 's',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': 'd',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'd',

    'hermes_py_050': 'o',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'o',
    'hermes_py_050_ft_cdna117k_ddg_st': 's',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 's',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 's',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'd',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'd',

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': 'd',
}


# --- per-model colours, copied from make_radial_plots_comparing_models.py -----
color_list = plt.get_cmap('tab20').colors

blue = color_list[0]
blue_light = color_list[1]
orange = color_list[2]
orange_light = color_list[3]
green = color_list[4]
green_light = color_list[5]
red = color_list[6]
red_light = color_list[7]
purple = color_list[8]
purple_light = color_list[9]
brown = color_list[10]
brown_light = color_list[11]
pink = color_list[12]
pink_light = color_list[13]
gray = color_list[14]
gray_light = color_list[15]
olive = color_list[16]
olive_light = color_list[17]
cyan = color_list[18]
cyan_light = color_list[19]

MODEL_TO_COLOR = {
    'stability_oracle': brown,
    'thermompnn': brown,

    'proteinmpnn_v_48_002': gray_light,
    'proteinmpnn_v_48_030': gray,

    'hermes_py_000': blue_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': red_light,
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': pink_light,
    'hermes_py_000_ft_cdna117k_ddg_st': purple_light,
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': olive_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': green_light,
    'hermes_py_000_ft_mega_thermompnn_ddg_st': cyan_light,
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange_light,

    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': pink,
    'hermes_py_050_ft_cdna117k_ddg_st': purple,
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': olive,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': green,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange,

    'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st': green,
}


def _lowest_similarity_tier(tier_names: list[str]) -> str:
    """Return the lowest-similarity tier (e.g. 'remote homolog (<40%)')."""
    return _sort_tiers(list(tier_names))[0]


def _pretty_tier_label(label: str) -> str:
    """Normalise tier labels for a legend shared across dbs.

    The "medium homolog (40-80%)" tier is called "different homologs" for the
    combined casp12+proteinmpnn db, so a single shared legend entry must cover
    both wordings.
    """
    low = label.lower()
    if "medium homolog" in low or "different" in low:
        return "medium homolog (40-80%) or different homologs"
    return label


def radial_plot_all_models_for_tier(
    ax: plt.Axes,
    models: list[str],
    top_level_key: str,
    metrics: Optional[list[str]] = None,
    bootstrap_ci: bool = True,
    linewidth: float = 2.0,
    markersize: float = 10,
    alpha_border: float = 0.75,
    alpha_ci: float = 0.12,
    fontsize: int = 14,
    show_values: bool = True,
):
    """Draw one polar radar plot overlaying *all* models for a single similarity
    tier (the lowest-similarity tier of ``top_level_key``).

    Each model is coloured via ``MODEL_TO_COLOR`` and marked via
    ``MODEL_TO_MARKER``.  When ``bootstrap_ci`` is True a shaded 5-95th-percentile
    band is drawn per model from its bootstrap JSON (mirroring the per-tier CI
    bands in ``radial_plot_for_key``).
    """
    if metrics is None:
        metrics = PLOT_METRICS

    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles += angles[1] / 2
    angles_closed = np.concatenate([angles, [angles[0]]])

    # Per-metric best value/model for the optional annotation.
    best_val_per_metric = [-1.0] * num_metrics
    best_model_per_metric = [None] * num_metrics

    for model in models:
        data = get_model_json_results(model, stratified_by_similarity=True)
        tier_data = data[top_level_key]
        tier = _lowest_similarity_tier(tier_data.keys())
        tier_metrics = tier_data[tier]

        values = []
        for m in metrics:
            json_key = next(jk for jk, disp in METRIC_KEY_TO_DISPLAY.items() if disp == m)
            values.append(_extract_metric(tier_metrics[json_key]))
        values_closed = values + [values[0]]

        color = MODEL_TO_COLOR[model]
        marker = MODEL_TO_MARKER.get(model, 'o')

        # --- optional CI band from bootstrap samples ------------------------
        if bootstrap_ci:
            try:
                bs_data = get_model_bootstrap_results(model)
                bs_metrics = bs_data[top_level_key][tier]
                lo_vals, hi_vals = [], []
                for m in metrics:
                    json_key = next(jk for jk, disp in METRIC_KEY_TO_DISPLAY.items() if disp == m)
                    lo, hi = _bootstrap_percentiles(bs_metrics[json_key])
                    lo_vals.append(lo)
                    hi_vals.append(hi)
                lo_closed = lo_vals + [lo_vals[0]]
                hi_closed = hi_vals + [hi_vals[0]]
                band_angles = np.concatenate([angles_closed, angles_closed[::-1]])
                band_radii = np.concatenate([hi_closed, lo_closed[::-1]])
                ax.fill(band_angles, band_radii, alpha=alpha_ci, color=color)
            except (FileNotFoundError, KeyError):
                print(
                    f"Warning: no bootstrap CI for {model} on {top_level_key}/{tier}.",
                    file=sys.stderr,
                )

        ax.plot(
            angles_closed, values_closed,
            marker=marker, ms=markersize, color=color,
            linewidth=linewidth, alpha=alpha_border,
            label=MODEL_TO_PRETTY_NAME.get(model, model),
        )

        for j, v in enumerate(values):
            if v > best_val_per_metric[j]:
                best_val_per_metric[j] = v
                best_model_per_metric[j] = model

    # --- annotate best (outermost) value per metric -------------------------
    if show_values:
        for j in range(num_metrics):
            best_val = best_val_per_metric[j]
            best_model = best_model_per_metric[j]
            shift = 0.12
            ax.text(
                angles[j], best_val + shift, f"{best_val:.2f}",
                ha="center", va="center", fontsize=fontsize - 2,
                color=MODEL_TO_COLOR[best_model],
            )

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


# DB_TO_MODELS = {
#     'casp12': [
#         'hermes_py_050',
#         'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
#         'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
#         'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
#         'hermes_py_050_ft_mega_thermompnn_ddg_st',
#         'proteinmpnn_v_48_030',
#     ],
#     'distillation': [
#         'hermes_py_050',
#         'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
#         'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
#         'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
#         'hermes_py_050_ft_mega_thermompnn_ddg_st',
#         'proteinmpnn_v_48_030',
#     ],
#     'proteinmpnn': [
#         'hermes_py_050',
#         'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
#         'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
#         'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
#         'hermes_py_050_ft_mega_thermompnn_ddg_st',
#         'proteinmpnn_v_48_030',
#     ],
#     'casp12_and_proteinmpnn': [
#         'hermes_py_050',
#         'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
#         'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
#         'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
#         'hermes_py_050_ft_mega_thermompnn_ddg_st',
#         'proteinmpnn_v_48_030',
#     ],
# }


DB_TO_MODELS = {
    'casp12': [
        'hermes_py_050',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'proteinmpnn_v_48_030',
    ],
    'distillation': [
        'hermes_py_050',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'proteinmpnn_v_48_030',
    ],
    'proteinmpnn': [
        'hermes_py_050',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'proteinmpnn_v_48_030',
    ],
    'casp12_and_proteinmpnn': [
        'hermes_py_050',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'proteinmpnn_v_48_030',
    ],
}


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bootstrap-ci",
        action="store_true",
        help="Shade 5-95th-percentile confidence intervals from bootstrap JSON files.",
    )
    parser.add_argument(
        "--pvalue",
        action="store_true",
        help=(
            "Compute two-sided bootstrap p-values (H0: metric = null baseline) with "
            "Holm-Bonferroni correction across all tier x metric tests per subplot. "
            "Significant results (adj p <= 0.05) are marked with * on the plot and "
            "written to a .tsv file next to the bootstrap JSON. "
            "If the .tsv file already exists it is loaded directly; use "
            "--recompute_pvalues to force recomputation."
        ),
    )
    parser.add_argument(
        "--recompute_pvalues",
        action="store_true",
        help=(
            "Force p-value recomputation even when a cached .tsv file is present. "
            "Has no effect if --pvalue is not set or if no .tsv file exists."
        ),
    )
    args = parser.parse_args()

    outdir = 'plots'
    os.makedirs(outdir, exist_ok=True)

    for db in ['casp12', 'proteinmpnn', 'casp12_and_proteinmpnn', 'distillation']:

        for coarse_str in ["_coarse", ""]:

            models = DB_TO_MODELS[db]

            ncols = 3
            nrows = len(models) // ncols
            if len(models) % ncols != 0:
                nrows += 1
            colsize = 4.5
            rowsize = 4.5
            fontsize = 13

            fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*colsize, nrows*rowsize), sharex=True, sharey=True, subplot_kw=dict(polar=True))

            for i, (model, ax) in enumerate(zip(models, axs.flatten())):
                data = get_model_json_results(model, stratified_by_similarity=True)
                top_level_key = f"blastp_on_{db}{coarse_str}"

                # Determine whether the bootstrap JSON is needed before loading it.
                # It is required for CI bands and for p-value computation; but if a
                # cached TSV is available (and recomputation is not forced) we can
                # skip loading it for the p-value path.
                tsv_path = _pvalue_tsv_path(model, top_level_key)
                pvalue_cached = (
                    args.pvalue
                    and not args.recompute_pvalues
                    and os.path.exists(tsv_path)
                )
                need_bootstrap = args.bootstrap_ci or (args.pvalue and not pvalue_cached)

                bootstrap_data = None
                if need_bootstrap:
                    try:
                        bootstrap_data = get_model_bootstrap_results(model)
                    except FileNotFoundError:
                        print(
                            f"Warning: no bootstrap file for {model}, skipping CI/p-values.",
                            file=sys.stderr,
                        )

                pvalue_results = None
                if args.pvalue:
                    if pvalue_cached:
                        pvalue_results = _load_pvalue_tsv(tsv_path)
                    elif bootstrap_data is not None:
                        if top_level_key in bootstrap_data:
                            pvalue_results = compute_bootstrap_pvalues(
                                bootstrap_data, top_level_key, PLOT_METRICS
                            )
                            _write_pvalue_tsv(tsv_path, pvalue_results, PLOT_METRICS)
                        else:
                            print(
                                f"Warning: key '{top_level_key}' not in bootstrap data for {model}.",
                                file=sys.stderr,
                            )

                if coarse_str == "":
                    tier_keys = list(data.get(top_level_key, {}).keys())
                    has_close = any("close homolog" in t.lower() for t in tier_keys)
                    focused_pair = ("remote homolog", "close homolog" if has_close else "medium homolog")
                else:
                    focused_pair = None

                radial_plot_for_key(
                    ax, data, top_level_key,
                    cmap_name="viridis", fontsize=fontsize,
                    bootstrap_data=bootstrap_data if args.bootstrap_ci else None,
                    pvalue_results=pvalue_results,
                    focused_significance_pair=focused_pair,
                )
                ax.set_title(MODEL_TO_PRETTY_NAME.get(model, model), fontsize=fontsize+2, pad=18)

            # Hide unused axes
            for ax in axs.flatten()[len(models):]:
                ax.set_visible(False)

            # Global suptitle
            pretty_db = f"Megascale test set - Blastp on {db}{coarse_str}".replace("_", " ").title()
            fig.suptitle(pretty_db, fontsize=fontsize + 6, fontweight="bold", y=0.97)

            # Single global legend from the first axes' handles
            handles, labels = axs.flatten()[0].get_legend_handles_labels()
            fig.legend(
                handles, labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=min(len(labels), 4),
                fontsize=fontsize,
                frameon=False,
            )

            plt.tight_layout(rect=[0, 0.05, 1, 0.97])
            plt.savefig(os.path.join(outdir, f"megascale_test_stratified_by_similarity_to_{db}{coarse_str}.png"), dpi=300, bbox_inches="tight")
            plt.savefig(os.path.join(outdir, f"megascale_test_stratified_by_similarity_to_{db}{coarse_str}.pdf"), dpi=300, bbox_inches="tight")
            plt.show()

    # ------------------------------------------------------------------ #
    # Combined figure: all dbs stacked one-per-row, all models in a       #
    # single row.  Mirrors the per-db subplot logic above but arranges    #
    # every db together (rows = dbs, cols = models).                      #
    # ------------------------------------------------------------------ #
    dbs = ['casp12', 'proteinmpnn', 'casp12_and_proteinmpnn', 'distillation']

    for coarse_str in ["_coarse", ""]:

        ncols = max(len(DB_TO_MODELS[db]) for db in dbs)
        nrows = len(dbs)
        colsize = 4.5
        rowsize = 3.6
        fontsize = 13

        fig, axs = plt.subplots(
            nrows=nrows, ncols=ncols,
            figsize=(ncols * colsize, nrows * rowsize),
            sharex=True, sharey=True, subplot_kw=dict(polar=True),
        )
        axs = np.atleast_2d(axs)

        legend_handles, legend_labels = None, None

        for row, db in enumerate(dbs):
            models = DB_TO_MODELS[db]

            for col in range(ncols):
                ax = axs[row, col]
                if col >= len(models):
                    ax.set_visible(False)
                    continue

                model = models[col]
                data = get_model_json_results(model, stratified_by_similarity=True)
                top_level_key = f"blastp_on_{db}{coarse_str}"

                # Determine whether the bootstrap JSON is needed before loading it.
                tsv_path = _pvalue_tsv_path(model, top_level_key)
                pvalue_cached = (
                    args.pvalue
                    and not args.recompute_pvalues
                    and os.path.exists(tsv_path)
                )
                need_bootstrap = args.bootstrap_ci or (args.pvalue and not pvalue_cached)

                bootstrap_data = None
                if need_bootstrap:
                    try:
                        bootstrap_data = get_model_bootstrap_results(model)
                    except FileNotFoundError:
                        print(
                            f"Warning: no bootstrap file for {model}, skipping CI/p-values.",
                            file=sys.stderr,
                        )

                pvalue_results = None
                if args.pvalue:
                    if pvalue_cached:
                        pvalue_results = _load_pvalue_tsv(tsv_path)
                    elif bootstrap_data is not None:
                        if top_level_key in bootstrap_data:
                            pvalue_results = compute_bootstrap_pvalues(
                                bootstrap_data, top_level_key, PLOT_METRICS
                            )
                            _write_pvalue_tsv(tsv_path, pvalue_results, PLOT_METRICS)
                        else:
                            print(
                                f"Warning: key '{top_level_key}' not in bootstrap data for {model}.",
                                file=sys.stderr,
                            )

                if coarse_str == "":
                    tier_keys = list(data.get(top_level_key, {}).keys())
                    has_close = any("close homolog" in t.lower() for t in tier_keys)
                    focused_pair = ("remote homolog", "close homolog" if has_close else "medium homolog")
                else:
                    focused_pair = None

                radial_plot_for_key(
                    ax, data, top_level_key,
                    cmap_name="viridis", fontsize=fontsize,
                    bootstrap_data=bootstrap_data if args.bootstrap_ci else None,
                    pvalue_results=pvalue_results,
                    focused_significance_pair=focused_pair,
                )
                # Model title only on the top row (larger, so it reads as a
                # column header for the whole column).
                if row == 0:
                    ax.set_title(
                        MODEL_TO_PRETTY_NAME.get(model, model),
                        fontsize=fontsize + 4, pad=26,
                    )

                # Row "side-title" (db name) on the left-most column, split onto
                # two stacked lines so the rotated text is shorter and does not
                # overlap the neighbouring row.
                if col == 0:
                    db_pretty = f"{db}{coarse_str}".replace("_", " ").title()
                    ax.text(
                        -0.42, 0.5, f"Blastp on\n{db_pretty}",
                        transform=ax.transAxes, rotation=90,
                        ha="center", va="center", multialignment="center",
                        fontsize=fontsize + 3,
                    )

                # Grab legend handles from the first populated axes.
                if legend_handles is None:
                    legend_handles, legend_labels = ax.get_legend_handles_labels()

        # Global suptitle
        fig.suptitle(
            f"Megascale test set{coarse_str}".replace("_", " ").title(),
            fontsize=fontsize + 6, fontweight="bold", y=0.985,
        )

        # Single global legend (tier labels normalised across dbs)
        if legend_handles is not None:
            pretty_labels = [_pretty_tier_label(l) for l in legend_labels]
            fig.legend(
                legend_handles, pretty_labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.01),
                ncol=min(len(pretty_labels), 4),
                fontsize=fontsize,
                frameon=False,
            )

        # Leave room for the suptitle (top) and legend (bottom), then open up
        # the inter-row/column gaps so no titles or labels overlap.
        plt.tight_layout(rect=[0.05, 0.04, 1, 0.98])
        plt.subplots_adjust(hspace=0.25, wspace=0.30)
        plt.savefig(os.path.join(outdir, f"megascale_test_stratified_by_similarity_all_dbs{coarse_str}.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(outdir, f"megascale_test_stratified_by_similarity_all_dbs{coarse_str}.pdf"), dpi=300, bbox_inches="tight")
        plt.show()

    # ------------------------------------------------------------------ #
    # All-models comparison on the LOW-similarity proteins shared between #
    # casp12 and proteinmpnn (lowest-similarity tier, e.g. remote homolog #
    # <40%).  One radial plot, all models overlaid, with bootstrap CIs.   #
    # ------------------------------------------------------------------ #
    for coarse_str in ["_coarse", ""]:

        db = "casp12_and_proteinmpnn"
        models = ['hermes_py_050',
                  'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0',
                  'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
                  'proteinmpnn_v_48_030']
        
        top_level_key = f"blastp_on_{db}{coarse_str}"
        fontsize = 16

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        radial_plot_all_models_for_tier(
            ax, models, top_level_key,
            bootstrap_ci=True, fontsize=fontsize,
        )

        # Determine the tier name actually plotted for the title.
        _ref_data = get_model_json_results(models[0], stratified_by_similarity=True)
        low_tier = _lowest_similarity_tier(_ref_data[top_level_key].keys())
        ax.set_title(
            f"Megascale test set\nLow similarity to casp12 & proteinmpnn\n({low_tier})",
            fontsize=fontsize + 2, pad=24, fontweight="bold",
        )

        handles = [
            Line2D([0], [0], marker=MODEL_TO_MARKER.get(m, 'o'), ms=10,
                   color=MODEL_TO_COLOR[m], lw=2, label=MODEL_TO_PRETTY_NAME.get(m, m))
            for m in models
        ]
        ax.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
            ncol=2, fontsize=fontsize - 3, frameon=False,
        )

        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"megascale_test_all_models_low_similarity_to_{db}{coarse_str}.png"), dpi=300, bbox_inches="tight")
        plt.savefig(os.path.join(outdir, f"megascale_test_all_models_low_similarity_to_{db}{coarse_str}.pdf"), dpi=300, bbox_inches="tight")
        plt.show()
