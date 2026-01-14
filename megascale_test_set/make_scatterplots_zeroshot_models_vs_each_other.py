
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, gaussian_kde


def get_model_df_and_pred_column(model, neutral_ddg_cutoff, prediction_version='pos'):

    if 'hermes' in model:
        if '__relaxed' in model:
            df = pd.read_csv(f'results_{model.split("__")[1]}/{model.split("__")[0]}/test_targets-{model.split("__")[0]}-use_mt_structure=1.csv')
            # pred_column = 'log_proba_mt_in_mt__minus__log_proba_wt_in_wt'
            pred_column = 'log_proba_mt_in_mt__minus__log_proba_wt_in_wt'
        else:
            df = pd.read_csv(f'results/{model}/test_targets-{model}-use_mt_structure=0.csv')
            pred_column = 'log_proba_mt__minus__log_proba_wt'
    elif 'proteinmpnn' in model:
        df = pd.read_csv(f'results/{model}/test_targets-num_seq_per_target=10-use_mt_structure=0.csv')
        pred_column = 'log_p_mt__minus__log_p_wt'
    elif 'thermompnn' in model:
        df = pd.read_csv(f'results/{model}/test_targets-thermompnn-use_mt_structure=0.csv')
        pred_column = 'neg_ddg_pred'

    df = df[df[pred_column].notnull()]

    # identify neutral mutations, then toss them
    df['neutral'] = df['score'].abs() <= neutral_ddg_cutoff
    df = df[~df['neutral']]
    
    df['true_stabilizing'] = df['score'] < -neutral_ddg_cutoff

    if prediction_version == 'pos_and_rank':
        df['predicted_stabilizing'] = (df[pred_column] > 0) | (df['rank_of_mut'] <= 2)
    elif prediction_version == 'pos':
        df['predicted_stabilizing'] = df[pred_column] > 0
    else:
        raise ValueError(f'Unknown prediction_version "{prediction_version}"')

    # make barplot divided by amino-acid type
    df['aa_wt'] = df['variant'].apply(lambda x: x[0])
    df['aa_mut'] = df['variant'].apply(lambda x: x[-1])

    return df, pred_column

MODEL_TO_PRETTY_NAME = {
    'stability_oracle': 'Stability-Oracle + cDNA117k',
    'thermompnn': 'ThermoMPNN + Megascale',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_$\mathit{relaxed}$_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + Megascale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + Megascale',

    # 'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    # 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    # 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    # 'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    # 'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    # 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + cDNA117k',
    # 'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    # 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + Megascale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + Megascale',

}

if __name__ == '__main__':

    models = ['proteinmpnn_v_48_030', 'hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred']
    model_pairs = [(m1, m2) for i, m1 in enumerate(models) for m2 in models[i+1:]]

    fontsize = 14

    ncols = 3
    nrows = len(model_pairs) // 3
    fig, axs = plt.subplots(figsize=(ncols*5, nrows*4), ncols=ncols, nrows=nrows)

    for i, (model1, model2) in enumerate(model_pairs):
        
        df_1, pred_col_1 = get_model_df_and_pred_column(model1, 0.0)
        df_2, pred_col_2 = get_model_df_and_pred_column(model2, 0.0)

        # align data-frames
        columns = ['pdbid', 'chainid', 'variant']
        df_2 = (
            df_2.set_index(columns)
            .loc[df_1.set_index(columns).index]
            .reset_index()
        )

        preds_1 = df_1[pred_col_1].values
        preds_2 = df_2[pred_col_2].values

        row = (i // 3) - 1
        col = i % 3
        ax = axs[row, col] if nrows > 1 else axs[col]

        x = preds_1
        y = preds_2

        xy = np.vstack([x, y])
        z = gaussian_kde(xy)(xy)

        # Sort the points by density so that densest points are on top
        idx = z.argsort()
        x, y, z = x[idx], y[idx], z[idx]

        # ---- scatter (keep handle) ----
        sc = ax.scatter(x, y, c=z, cmap='cividis')  # NEW

        # ---- per-axes colorbar ----
        cbar = fig.colorbar(sc, ax=ax)               # NEW
        cbar.ax.tick_params(labelsize=fontsize - 4) # optional
        cbar.set_label('density', fontsize=fontsize - 2)  # optional

        # set xlim and ylim to be equal
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        lim = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
        ax.set_xlim(lim)
        ax.set_ylim(lim)

        # draw diagonal y = x line
        ax.plot(lim, lim, color='black', linestyle='--')

        # display pearson correlation between each other
        ax.text(
            0.95, 0.05,               # x, y in axes coordinates (near bottom-left)
            f"Pr: {pearsonr(preds_1, preds_2)[0]:.2f}",
            transform=ax.transAxes,   # interpret coordinates in axes fraction
            fontsize=fontsize,
            va='bottom', ha='right'    # vertical/horizontal alignment
        )

        # xlabel and ylabel
        ax.set_xlabel(MODEL_TO_PRETTY_NAME[model1] + r' $\Delta \hat F$', fontsize=fontsize)
        ax.set_ylabel(MODEL_TO_PRETTY_NAME[model2] + r' $\Delta \hat F$', fontsize=fontsize)

        ax.tick_params(axis='both', labelsize=fontsize-2)

    
    plt.tight_layout()
    plt.savefig('zeroshot_models_against_each_other.png', dpi=300)
    # plt.savefig('zeroshot_models_against_each_other.pdf', dpi=300)
    plt.close()

