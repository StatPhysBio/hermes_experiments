
'''
Radial plot showing, per HERMES model:
  - the ENSEMBLE prediction prominently (full-color line + markers), from results/
  - the spread of the 10 INDIVIDUAL models faintly, as a translucent band
    spanning the per-metric [min, max] across the single models, from results_single_models/

Both ensemble and single models are evaluated on the SAME dataset (megascale),
so the comparison is apples-to-apples.
'''

import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

from typing import *


ENSEMBLE_DIR = 'results'
SINGLE_MODELS_DIR = 'results_single_models'

metrics = ['pearsonr', 'spearmanr', 'accuracy', 'auroc', 'precision', 'recall', 'f1-score']


def _metrics_from_overall(overall: dict) -> dict:
    '''Map a json "overall" block to the metric names used on the plot.
    Correlations are negated to show magnitude (predictions are anti-correlated with ddg).'''
    return {
        'pearsonr': -overall['pearson'][0],
        'spearmanr': -overall['spearman'][0],
        'accuracy': overall['accuracy'],
        'auroc': overall['auroc'],
        'precision': overall['precision'],
        'recall': overall['recall'],
        'f1-score': overall['f1_score'],
    }


def _ensemble_json_path(model: str) -> str:
    # non-hermes baselines use a different filename stem in their results/ folder
    # (check hermes first: some hermes models contain "thermompnn" in their name)
    if 'hermes' in model:
        stem = f'test_targets-{model}-use_mt_structure=0'
    elif 'proteinmpnn' in model:
        stem = 'test_targets-num_seq_per_target=10-use_mt_structure=0'
    elif 'thermompnn' in model:
        stem = 'test_targets-thermompnn-use_mt_structure=0'
    else:
        stem = f'test_targets-{model}-use_mt_structure=0'
    return os.path.join(ENSEMBLE_DIR, model, f'{stem}_correlations.json')


def get_ensemble_metrics(model: str) -> dict:
    with open(_ensemble_json_path(model)) as f:
        results = json.load(f)
    return _metrics_from_overall(results['overall'])


def get_single_models_metrics(model: str) -> list[dict]:
    '''Return a list of per-metric dicts, one per individual model in the ensemble.'''
    pattern = os.path.join(SINGLE_MODELS_DIR, model,
                           f'test_targets-{model}-use_mt_structure=0-model_idx=*_correlations.json')
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(p.split('model_idx=')[1].split('_')[0]))
    out = []
    for p in paths:
        with open(p) as f:
            results = json.load(f)
        out.append(_metrics_from_overall(results['overall']))
    return out


# ------------------------------------------------------------------ colors / style

color_list = plt.get_cmap('tab20').colors
blue, blue_light = color_list[0], color_list[1]
orange, orange_light = color_list[2], color_list[3]
green, green_light = color_list[4], color_list[5]
red, red_light = color_list[6], color_list[7]
purple, purple_light = color_list[8], color_list[9]
brown, brown_light = color_list[10], color_list[11]
gray, gray_light = color_list[14], color_list[15]
cyan, cyan_light = color_list[18], color_list[19]

MODEL_TO_COLOR = {
    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,
    'proteinmpnn_v_48_030': gray,
    'thermompnn': brown,
}

MODEL_TO_MARKER = {
    'hermes_py_050': 'o',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'd',
    'proteinmpnn_v_48_030': 'D',
    'thermompnn': 'P',
}

MODEL_TO_PRETTY_NAME = {
    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',
    'thermompnn': 'ThermoMPNN (+ Megascale)',
}


# ------------------------------------------------------------------ plotting

def make_ensemble_vs_singles_radial_plot(models: list[str],
                                         filepath: str,
                                         show_best: bool = True,
                                         show_single_lines: bool = False,
                                         colsize: float = 8.0,
                                         rowsize: float = 8.0,
                                         fontsize: int = 21,
                                         band_alpha: float = 0.35,
                                         ensemble_line_alpha: float = 0.9,
                                         ensemble_fill_alpha: float = 0.05):

    fig, ax = plt.subplots(figsize=(colsize, rowsize), subplot_kw=dict(polar=True))

    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles += angles[1] / 2
    angles = angles.tolist()
    angles += angles[:1]  # close the loop
    angles = np.array(angles)

    ensemble_metrics = {}  # model -> per-metric dict, used for the best-value annotation

    for model in models:
        color = MODEL_TO_COLOR[model]

        # ---- single models: faint band spanning [min, max] per metric
        # (baselines like proteinmpnn / thermompnn have no single-model results -> ensemble line only)
        singles = get_single_models_metrics(model)
        if singles:
            single_arr = np.array([[s[m] for m in metrics] for s in singles])  # (n_single, n_metric)
            lower = single_arr.min(axis=0)
            upper = single_arr.max(axis=0)
            lower = np.concatenate([lower, lower[:1]])
            upper = np.concatenate([upper, upper[:1]])
            ax.fill_between(angles, lower, upper, color=color, alpha=band_alpha, linewidth=0, zorder=1)

            # optionally also draw each individual model as a very faint thin line
            if show_single_lines:
                for row in single_arr:
                    vals = np.concatenate([row, row[:1]])
                    ax.plot(angles, vals, color=color, linewidth=0.6, alpha=0.25, zorder=2)

        # ---- ensemble: prominent full-color line + markers
        ens = get_ensemble_metrics(model)
        ensemble_metrics[model] = ens
        ens_vals = np.array([ens[m] for m in metrics])
        ens_vals = np.concatenate([ens_vals, ens_vals[:1]])
        ax.plot(angles, ens_vals, marker=MODEL_TO_MARKER[model], ms=10, color=color,
                label=MODEL_TO_PRETTY_NAME[model], linewidth=2.5, alpha=ensemble_line_alpha, zorder=4)

    # ---- annotate, per metric, only the highest ensemble value, colored by the winning model
    if show_best:
        shift = 0.12
        for angle, metric in zip(angles[:-1], metrics):
            best_model = max(models, key=lambda m: ensemble_metrics[m][metric])
            best_value = ensemble_metrics[best_model][metric]
            ax.text(angle - shift, best_value + shift, f'{best_value:.2f}',
                    ha='center', va='center', fontsize=fontsize - 4,
                    color=MODEL_TO_COLOR[best_model], zorder=5)

    # ---- axis cosmetics
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=fontsize)
    ax.set_ylim(0, 0.85)

    for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        x_angle = np.degrees(angle)
        if x_angle <= 90 or x_angle >= 270:
            label.set_horizontalalignment('left')
        else:
            label.set_horizontalalignment('right')
        label.set_rotation(x_angle)
        label.set_rotation_mode('anchor')
        label.set_fontsize(fontsize - 1)

    # ---- legend: solid line = ensemble, band swatch = single-model spread
    handles = [Line2D([0], [0], marker=MODEL_TO_MARKER[m], ms=10, color=MODEL_TO_COLOR[m],
                      lw=2.5, label=MODEL_TO_PRETTY_NAME[m]) for m in models]
    handles.append(Patch(facecolor='gray', alpha=band_alpha,
                         label='single-model spread (min-max of 10)'))
    ax.legend(handles=handles, loc='upper center', fontsize=fontsize - 3,
              bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)

    plt.tight_layout()
    if filepath.endswith('.png') or filepath.endswith('.pdf'):
        filepath = filepath[:-4]
    plt.savefig(filepath + '.png', bbox_inches='tight')
    plt.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':

    os.makedirs('plots', exist_ok=True)

    # hermes models (have single-model results -> get a spread band)
    hermes_models = [
        'hermes_py_050',
        'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
        'hermes_py_050_ft_mega_thermompnn_ddg_st',
    ]
    # baselines (ensemble only, no single-model spread)
    baseline_models = [
        'proteinmpnn_v_48_030',
        'thermompnn',
    ]
    models = baseline_models + hermes_models

    # all models together: annotate only the best value per metric, colored by the winning model
    make_ensemble_vs_singles_radial_plot(
        models,
        'plots/megascale_radial_ensemble_vs_single_models__all',
        show_best=True,
    )

    # one plot per hermes model (cleaner; shows values + optional single lines)
    for model in hermes_models:
        make_ensemble_vs_singles_radial_plot(
            [model],
            f'plots/megascale_radial_ensemble_vs_single_models__{model}',
            show_best=True,
            show_single_lines=True,
        )

    print('Done. Wrote plots to plots/megascale_radial_ensemble_vs_single_models__*.png/pdf')
