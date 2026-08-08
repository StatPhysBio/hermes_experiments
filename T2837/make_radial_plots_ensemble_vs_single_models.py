
'''
Radial plot showing, per HERMES model (T2837 dataset):
  - the ENSEMBLE prediction prominently (full-color line + markers), from results/
  - the spread of the individual models faintly, as a translucent band
    spanning the per-metric [min, max] across the single models, from results_single_models/

The single-model runs only produced prediction CSVs (no *_correlations.json), so
metrics are computed here directly from the CSVs, using the exact same definitions
as T2837/correlations.py. For consistency the ensemble metrics are computed the same
way (from results/<model>/...csv), which reproduces the existing *_correlations.json
"overall" values and additionally provides f1-score.
'''

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score, f1_score

## for compatibility with illustrator
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

from typing import *


ENSEMBLE_DIR = 'results'
SINGLE_MODELS_DIR = 'results_single_models'
SYSTEM = 'T2837_ddg_experimental'

metrics = ['pearsonr', 'spearmanr', 'accuracy', 'auroc', 'precision', 'recall', 'f1-score']


def _pred_column(model: str) -> str:
    '''Prediction column per model, matching T2837/correlations.py / megascale utils.'''
    if 'hermes' in model:
        return 'log_proba_mt__minus__log_proba_wt'
    elif 'proteinmpnn' in model:
        return 'log_p_mt__minus__log_p_wt'
    elif 'stability_oracle' in model:
        return 'neg_ddg_pred'
    else:
        raise ValueError(f'unknown prediction column for model {model}')


def _model_filename_stem(model: str) -> str:
    '''The stem used in this model's result CSV/JSON filenames.'''
    if 'proteinmpnn' in model:
        return 'num_seq_per_target=10'
    else:
        return model  # hermes and stability_oracle use their own name


def _metrics_from_csv(csv_path: str, pred_column: str) -> dict:
    '''Compute the "overall" metrics from a predictions CSV, matching T2837/correlations.py.
    Correlations are negated to show magnitude (predictions anti-correlate with ddg).'''
    df = pd.read_csv(csv_path)
    exp = df['score'].values
    pred = df[pred_column].values

    mask = np.logical_and(~np.isnan(exp), ~np.isnan(pred))
    exp = exp[mask]
    pred = pred[mask]

    exp_stab = (exp <= 0).astype(int)   # experimentally stabilizing
    pred_stab = (pred >= 0).astype(int)  # predicted stabilizing

    return {
        'pearsonr': -pearsonr(exp, pred)[0],
        'spearmanr': -spearmanr(exp, pred)[0],
        'accuracy': accuracy_score(exp_stab, pred_stab),
        'auroc': roc_auc_score(exp_stab, pred),
        'precision': precision_score(exp_stab, pred_stab),
        'recall': recall_score(exp_stab, pred_stab),
        'f1-score': f1_score(exp_stab, pred_stab),
    }


def get_ensemble_metrics(model: str) -> dict:
    stem = _model_filename_stem(model)
    csv_path = os.path.join(ENSEMBLE_DIR, model, f'{SYSTEM}-{stem}-use_mt_structure=0.csv')
    return _metrics_from_csv(csv_path, _pred_column(model))


def get_single_models_metrics(model: str) -> list[dict]:
    '''One per-metric dict per individual model in the ensemble.
    Baselines (proteinmpnn / stability_oracle) have no single-model runs -> empty list.'''
    pattern = os.path.join(SINGLE_MODELS_DIR, model,
                           f'{SYSTEM}-{model}-use_mt_structure=0-model_idx=*.csv')
    paths = [p for p in glob.glob(pattern) if 'correlations' not in p]
    paths = sorted(paths, key=lambda p: int(p.split('model_idx=')[1].split('.')[0].split('_')[0]))
    return [_metrics_from_csv(p, _pred_column(model)) for p in paths]


# ------------------------------------------------------------------ colors / style

color_list = plt.get_cmap('tab20').colors
blue, orange, green, red, purple = (color_list[0], color_list[2], color_list[4],
                                    color_list[6], color_list[8])
brown, gray = color_list[10], color_list[14]

MODEL_TO_COLOR = {
    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_cdna117k_ddg_st': purple,
    'proteinmpnn_v_48_030': gray,
    'stability_oracle': brown,
}

MODEL_TO_MARKER = {
    'hermes_py_050': 'o',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'o',
    'hermes_py_050_ft_cdna117k_ddg_st': 's',
    'proteinmpnn_v_48_030': 'D',
    'stability_oracle': 'P',
}

MODEL_TO_PRETTY_NAME = {
    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',
    'stability_oracle': 'Stability-Oracle (+ cDNA117k)',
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
                                         ensemble_line_alpha: float = 0.9):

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
        # (baselines like proteinmpnn / stability_oracle have no single-model results -> ensemble line only)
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
        for j, (angle, metric) in enumerate(zip(angles[:-1], metrics)):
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
                         label='single-model spread (min-max)'))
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
        'hermes_py_050_ft_cdna117k_ddg_st',
    ]
    # baselines (ensemble only, no single-model spread)
    baseline_models = [
        'proteinmpnn_v_48_030',
        'stability_oracle',
    ]
    models = baseline_models + hermes_models

    # all models together: annotate only the best value per metric, colored by the winning model
    make_ensemble_vs_singles_radial_plot(
        models,
        'plots/T2837_radial_ensemble_vs_single_models__all',
        show_best=True,
    )

    # one plot per hermes model (cleaner; shows values + individual single-model lines)
    for model in hermes_models:
        make_ensemble_vs_singles_radial_plot(
            [model],
            f'plots/T2837_radial_ensemble_vs_single_models__{model}',
            show_best=True,
            show_single_lines=True,
        )

    print('Done. Wrote plots to plots/T2837_radial_ensemble_vs_single_models__*.png/pdf')
