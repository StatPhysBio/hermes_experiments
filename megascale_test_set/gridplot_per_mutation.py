
'''

Make a gridplot per model.
Each entry corresponds to a mutation.
Each entry is colored by the proportion of correctly predicted stabilizing mutations for that site.

Also make single gridplot colors by the number of stabilizing mutations.


Repeat the above with destabilizing mutations.


'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score

# from hermes.utils.protein_naming import ol_to_ind_size, ind_to_ol_size
from utils import get_model_df_and_dir_and_pred_column

ind_to_ol_property = 'GPCAVILMFYWSTNQRHKDE'
ol_to_ind_property = {ol: i for i, ol in enumerate(ind_to_ol_property)}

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

special_cases = gray
hydrophobic = orange
polar = purple
positive = red
negative = blue

AA_TO_COLOR = {
    # special cases
    'G': special_cases,
    'P': special_cases,
    'C': special_cases,
    # hydrophobic
    'A': hydrophobic,
    'V': hydrophobic,
    'I': hydrophobic,
    'L': hydrophobic,
    'M': hydrophobic,
    'F': hydrophobic,
    'Y': hydrophobic,
    'W': hydrophobic,
    # polar, not charged
    'S': polar,
    'T': polar,
    'N': polar,
    'Q': polar,
    # positively charged
    'R': positive,
    'H': positive,
    'K': positive,
    # negatively charged
    'D': negative,
    'E': negative,
}

AA_TO_AA_TYPE = {
    # special cases
    'G': 'special cases',
    'P': 'special cases',
    'C': 'special cases',
    # hydrophobic
    'A': 'hydrophobic',
    'V': 'hydrophobic',
    'I': 'hydrophobic',
    'L': 'hydrophobic',
    'M': 'hydrophobic',
    'F': 'hydrophobic',
    'Y': 'hydrophobic',
    'W': 'hydrophobic',
    # polar, not charged
    'S': 'polar unch.',
    'T': 'polar unch.',
    'N': 'polar unch.',
    'Q': 'polar unch.',
    # positively charged
    'R': 'positive ch.',
    'H': 'positive ch.',
    'K': 'positive ch.',
    # negatively charged
    'D': 'negative ch.',
    'E': 'negative ch.',
}
AA_TYPES_IN_ORDER = ['special cases', 'hydrophobic', 'polar unch.', 'positive ch.', 'negative ch.']

AA_TO_SIZE_BUCKET = {
    'G': 'small',
    'A': 'small',
    'S': 'small',
    'C': 'small',
    'T': 'small',
    'P': 'small',
    'D': 'small',

    'N': 'medium',
    'V': 'medium',
    'E': 'medium',
    'Q': 'medium',
    'L': 'medium',
    'I': 'medium',

    'M': 'large',
    'H': 'large',
    'K': 'large',
    'F': 'large',
    'R': 'large',
    'Y': 'large',
    'W': 'large'
}
SIZE_BUCKETS_IN_ORDER = ['small', 'medium', 'large']


def make_plot_bucketed(matrix, marginal_x, marginal_y, matrix_denom, denom_x, denom_y, bucket_labels, name, prediction_version):

    L = len(bucket_labels)

    if name == 'auroc':
        cmap = 'coolwarm'
        textcolor_condition = lambda x: abs(x - 0.5) < 0.3
    else:
        cmap = 'Reds'
        textcolor_condition = lambda x: x < 0.6
        
    plt.figure(figsize=(10, 10))

    fontsize = 20

    # Define grid for plotting
    fig = plt.figure(figsize=(7, 7))
    if L == 5:
        gs = fig.add_gridspec(2, 2, width_ratios=(5, 1), height_ratios=(1, 5), hspace=0.08, wspace=0.08)
    elif L == 3:
        gs = fig.add_gridspec(2, 2, width_ratios=(3, 1), height_ratios=(1, 3), hspace=0.08, wspace=0.08)

    # Heatmap (Joint Distribution)
    ax_joint = fig.add_subplot(gs[1, 0])

    ax_joint.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(L):
    #     for j in range(L):
    #         plt.text(j, i, int(matrix_denom[i, j]), ha='center', va='center', color='black' if textcolor_condition(matrix[i, j]) else 'white', fontsize=fontsize-4)

    # plt.colorbar()
    # ax_joint.set_title(f'{model} {prediction_version} - {name}')
    ax_joint.set_xticks(np.arange(L), bucket_labels, fontsize=fontsize-3, rotation=45)
    ax_joint.set_yticks(np.arange(L), bucket_labels, fontsize=fontsize-3)
    ax_joint.set_xlabel('mutant amino-acid', fontsize=fontsize)
    ax_joint.set_ylabel('wild-type amino-acid', fontsize=fontsize)


    # Marginal heatmap - Top (X-axis)
    ax_marg_x = fig.add_subplot(gs[0, 0])
    ax_marg_x.imshow(marginal_x.reshape(1, L), cmap=cmap, vmin=0, vmax=1)
    # ax_marg_x.set_xticks(np.arange(L), bucket_labels, fontsize=fontsize-3)
    ax_marg_x.set_xticks([])
    ax_marg_x.set_yticks([])
    ax_marg_x.set_title(f'{name} for {MODEL_TO_PRETTY_NAME[model]}', fontsize=fontsize)

    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(L):
    #     plt.text(i, 0, int(denom_x[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_x[i]) else 'white', fontsize=fontsize-4)
    
    # Marginal heatmap - Right (Y-axis)
    ax_marg_y = fig.add_subplot(gs[1, 1])
    ax_marg_y.imshow(marginal_y.reshape(L, 1), cmap=cmap, vmin=0, vmax=1)
    ax_marg_y.set_xticks([])
    ax_marg_y.set_yticks([])
    # ax_marg_y.set_yticks(np.arange(L), bucket_labels, fontsize=fontsize-3)

    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(L):
    #     plt.text(0, i, int(denom_y[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_y[i]) else 'white', fontsize=fontsize-4)

    if L == 3:
        plt.subplots_adjust(left=0.2, right=0.95, top=0.95, bottom=0.2)
    elif L == 5:
        plt.subplots_adjust(left=0.25, right=0.95, top=0.95, bottom=0.25)

    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.png'))
    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.pdf'))
    plt.close()

    # make colorbar of reds from 0 to 1, in its own figure
    fig = plt.figure(figsize=(1, 8))
    ax = fig.add_subplot(111)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1)), cax=ax, orientation='vertical')
    ax.tick_params(labelsize=fontsize-2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}_{prediction_version}.png'))
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}_{prediction_version}.pdf'))
    plt.close()


def make_plot(matrix, marginal_x, marginal_y, matrix_denom, denom_x, denom_y, name, prediction_version):

    if name == 'auroc':
        cmap = 'coolwarm'
        textcolor_condition = lambda x: abs(x - 0.5) < 0.3
    else:
        cmap = 'Reds'
        textcolor_condition = lambda x: x < 0.6
    
    aminoacids_in_order = [ind_to_ol_property[i] for i in range(20)]

    # make entries nan if denominator is less than 5

        
    plt.figure(figsize=(10, 10))

    fontsize = 20

    # Define grid for plotting
    fig = plt.figure(figsize=(8, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=(5, 0.5), height_ratios=(0.5, 5), hspace=0.05, wspace=0.05)

    # Heatmap (Joint Distribution)
    ax_joint = fig.add_subplot(gs[1, 0])

    ax_joint.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
    # put denominator in the heatmap cells, color the text based upon the background color
    for i in range(20):
        for j in range(20):
            plt.text(j, i, int(matrix_denom[i, j]), ha='center', va='center', color='black' if textcolor_condition(matrix[i, j]) else 'white', fontsize=9)

    # plt.colorbar()
    # ax_joint.set_title(f'{model} {prediction_version} - {name}')
    ax_joint.set_xticks(np.arange(20), [ind_to_ol_property [i] for i in range(20)], fontsize=fontsize-2)
    ax_joint.set_yticks(np.arange(20), [ind_to_ol_property [i] for i in range(20)], fontsize=fontsize-2)
    for aa_i, aa in enumerate(aminoacids_in_order):
        plt.setp(ax_joint.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        plt.setp(ax_joint.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
    ax_joint.set_xlabel('mutant amino-acid', fontsize=fontsize+5)
    ax_joint.set_ylabel('wild-type amino-acid', fontsize=fontsize+5)


    # Marginal heatmap - Top (X-axis)
    ax_marg_x = fig.add_subplot(gs[0, 0])
    ax_marg_x.imshow(marginal_x.reshape(1, 20), cmap=cmap, vmin=0, vmax=1)
    ax_marg_x.set_xticks(np.arange(20), [ind_to_ol_property [i] for i in range(20)], fontsize=fontsize-2)
    ax_marg_x.set_yticks([])
    for aa_i, aa in enumerate(aminoacids_in_order):
        plt.setp(ax_marg_x.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        # plt.setp(ax_marg_x.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
    ax_marg_x.set_title(f'{name} for {MODEL_TO_PRETTY_NAME[model]}', fontsize=fontsize)

    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(20):
    #     plt.text(i, 0, int(denom_x[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_x[i]) else 'white', fontsize=8)
    
    # Marginal heatmap - Right (Y-axis)
    ax_marg_y = fig.add_subplot(gs[1, 1])
    ax_marg_y.imshow(marginal_y.reshape(20, 1), cmap=cmap, vmin=0, vmax=1)
    ax_marg_y.set_xticks([])
    ax_marg_y.set_yticks(np.arange(20), [ind_to_ol_property [i] for i in range(20)], fontsize=fontsize-2)
    for aa_i, aa in enumerate(aminoacids_in_order):
        # plt.setp(ax_marg_y.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        plt.setp(ax_marg_y.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])

    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(20):
    #     plt.text(0, i, int(denom_y[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_y[i]) else 'white', fontsize=8)

    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.png'))
    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.pdf'))
    plt.close()

    # make colorbar of reds from 0 to 1, in its own figure
    fig = plt.figure(figsize=(1, 8))
    ax = fig.add_subplot(111)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1)), cax=ax, orientation='vertical')
    ax.tick_params(labelsize=fontsize-2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}.png'))
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}.pdf'))
    plt.close()


MODEL_TO_PRETTY_NAME = {
    'stability_oracle': 'Stability-Oracle + cDNA117k',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': 'HERMES-fixed 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': 'HERMES-FT_relaxed 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': 'HERMES-fixed 0.00 + cDNA117k',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.00 + cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 'HERMES-FT_relaxed 0.00 + cDNA117k',

    'hermes_py_050': 'HERMES-fixed 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES-FT_relaxed 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES-fixed 0.50 + cDNA117k',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': 'HERMES-relaxed 0.50 + cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': 'HERMES-FT_relaxed 0.50 + cDNA117k',

    'hermes_py_000_ft_mega_thermompnn_ddg_st': 'HERMES-fixed 0.00 + MegaScale',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES-fixed 0.50 + MegaScale',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'HERMES-FT_relaxed 0.00 + MegaScale',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': 'HERMES-FT_relaxed 0.50 + MegaScale',

    'thermompnn': 'ThermoMPNN',
}


# models = ['hermes_py_000', 'hermes_py_050', 'hermes_py_000_ft_ros_ddg_st', 'hermes_py_050_ft_ros_ddg_st', 'proteinmpnn_v_48_002', 'proteinmpnn_v_48_030']
# models = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'proteinmpnn_v_48_030']
models = ['hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_mega_thermompnn_ddg_st', 'thermompnn']

for neutral_ddg_cutoff in [0.0]: # , 0.5]:

    assert neutral_ddg_cutoff >= 0
    neutral_ddg_cutoff_name = f'_neutral{str(neutral_ddg_cutoff).replace(".", "p")}'

    output_dir = 'plots_grid_new'
    os.makedirs(output_dir, exist_ok=True)

    for model in models:

        df, directory, df_path, pred_column = get_model_df_and_dir_and_pred_column(model)

        df = df[df[pred_column].notnull()]

        # identify neutral mutations, then toss them
        df['neutral'] = df['score'].abs() <= neutral_ddg_cutoff
        df = df[~df['neutral']]
        
        df['true_stabilizing'] = df['score'] < -neutral_ddg_cutoff


        # make predicted-stabilizing columns: either predicted score is positive, or rank is 2 or lower
        # do the same with considering "stabilizing" prediction only if predicted score is positive
        for prediction_version in ['pos']: # ['pos', 'pos_and_rank']

            if 'proteinmpnn' in model and prediction_version == 'pos_and_rank':
                continue

            if prediction_version == 'pos_and_rank':
                df['predicted_stabilizing'] = (df[pred_column] > 0) | (df['rank_of_mut'] <= 2)
            elif prediction_version == 'pos':
                df['predicted_stabilizing'] = df[pred_column] > 0
            else:
                raise ValueError(f'Unknown prediction_version "{prediction_version}"')

            # make barplot divided by amino-acid type
            df['aa_wt'] = df['variant'].apply(lambda x: x[0])
            df['aa_mut'] = df['variant'].apply(lambda x: x[-1])


            ## make gridplot / heatmap, 20x20

            # make a matrix of size 20x20, where each entry is the proportion of correctly predicted stabilizing mutations for that site
            matrix_true_pos = np.zeros((20, 20))
            matrix_pred_pos = np.zeros((20, 20))
            matrix_true_and_pred_pos = np.zeros((20, 20))

            for i, row in df.iterrows():
                ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
                ind_wt, ind_mut = ol_to_ind_property[ol_wt], ol_to_ind_property[ol_mut]

                matrix_true_pos[ind_wt, ind_mut] += row['true_stabilizing']
                matrix_pred_pos[ind_wt, ind_mut] += row['predicted_stabilizing']
                matrix_true_and_pred_pos[ind_wt, ind_mut] += row['true_stabilizing'] and row['predicted_stabilizing']
            
            matrix_recall = matrix_true_and_pred_pos / matrix_true_pos
            matrix_precision = matrix_true_and_pred_pos / matrix_pred_pos

            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_true_pos, axis=0)
            denom_y = np.nansum(matrix_true_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot(matrix_recall, marginal_x, marginal_y, matrix_true_pos, denom_x, denom_y, 'recall', prediction_version + neutral_ddg_cutoff_name)

            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_pred_pos, axis=0)
            denom_y = np.nansum(matrix_pred_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot(matrix_precision, marginal_x, marginal_y, matrix_pred_pos, denom_x, denom_y, 'precision', prediction_version + neutral_ddg_cutoff_name)


            matrix_auroc = np.full((20, 20), np.nan)
            matrix_f1 = np.full((20, 20), np.nan)
            matrix_all = np.zeros((20, 20))
            df['wtmt'] = df['aa_wt'] + df['aa_mut']
            
            # split into wtmt groups, compute auroc
            for wtmt in df['wtmt'].unique():
                df_wtmt = df[df['wtmt'] == wtmt]
                try:
                    matrix_auroc[ol_to_ind_property[wtmt[0]], ol_to_ind_property[wtmt[1]]] = roc_auc_score(df_wtmt['true_stabilizing'], df_wtmt[pred_column])
                    matrix_f1[ol_to_ind_property[wtmt[0]], ol_to_ind_property[wtmt[1]]] = f1_score(df_wtmt['true_stabilizing'], df_wtmt['predicted_stabilizing'])
                except:
                    matrix_auroc[ol_to_ind_property[wtmt[0]], ol_to_ind_property[wtmt[1]]] = np.nan
                matrix_all[ol_to_ind_property[wtmt[0]], ol_to_ind_property[wtmt[1]]] = len(df_wtmt)
            
            marginal_x_auroc = np.full(20, np.nan)
            marginal_x_f1 = np.full(20, np.nan)
            marginal_y_auroc = np.full(20, np.nan)
            marginal_y_f1 = np.full(20, np.nan)
            denom_x = np.zeros(20)
            denom_y = np.zeros(20)

            for wt in df['aa_wt'].unique():
                df_wt = df[df['aa_wt'] == wt]
                try:
                    marginal_y_auroc[ol_to_ind_property[wt]] = roc_auc_score(df_wt['true_stabilizing'], df_wt[pred_column])
                    marginal_y_f1[ol_to_ind_property[wt]] = f1_score(df_wt['true_stabilizing'], df_wt['predicted_stabilizing'])
                except:
                    marginal_y_auroc[ol_to_ind_property[wt]] = np.nan
                denom_y[ol_to_ind_property[wt]] = len(df_wt)
            
            for mt in df['aa_mut'].unique():
                df_mt = df[df['aa_mut'] == mt]
                try:
                    marginal_x_auroc[ol_to_ind_property[mt]] = roc_auc_score(df_mt['true_stabilizing'], df_mt[pred_column])
                    marginal_x_f1[ol_to_ind_property[mt]] = f1_score(df_mt['true_stabilizing'], df_mt['predicted_stabilizing'])
                except Exception as e:
                    marginal_x_auroc[ol_to_ind_property[mt]] = np.nan
                    print(e)
                denom_x[ol_to_ind_property[mt]] = len(df_mt)
            
            make_plot(matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y, 'auroc', prediction_version + neutral_ddg_cutoff_name)
            make_plot(matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y, 'f1-score', prediction_version + neutral_ddg_cutoff_name)




            ## make gridplot / heatmap bucketed by amino-acid type
            # make a matrix of size LxL, where each entry is the proportion of correctly predicted stabilizing mutations for that site

            L = len(AA_TYPES_IN_ORDER)
            matrix_true_pos = np.zeros((L, L))
            matrix_pred_pos = np.zeros((L, L))
            matrix_true_and_pred_pos = np.zeros((L, L))

            for i, row in df.iterrows():
                ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
                ind_wt, ind_mut = AA_TYPES_IN_ORDER.index(AA_TO_AA_TYPE[ol_wt]), AA_TYPES_IN_ORDER.index(AA_TO_AA_TYPE[ol_mut])

                matrix_true_pos[ind_wt, ind_mut] += row['true_stabilizing']
                matrix_pred_pos[ind_wt, ind_mut] += row['predicted_stabilizing']
                matrix_true_and_pred_pos[ind_wt, ind_mut] += row['true_stabilizing'] and row['predicted_stabilizing']
            
            matrix_recall = matrix_true_and_pred_pos / matrix_true_pos
            matrix_precision = matrix_true_and_pred_pos / matrix_pred_pos

            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_true_pos, axis=0)
            denom_y = np.nansum(matrix_true_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot_bucketed(matrix_recall, marginal_x, marginal_y, matrix_true_pos, denom_x, denom_y, AA_TYPES_IN_ORDER, 'recall', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_type')


            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_pred_pos, axis=0)
            denom_y = np.nansum(matrix_pred_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot_bucketed(matrix_precision, marginal_x, marginal_y, matrix_pred_pos, denom_x, denom_y, AA_TYPES_IN_ORDER, 'precision', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_type')


            matrix_auroc = np.full((L, L), np.nan)
            matrix_f1 = np.full((L, L), np.nan)
            matrix_all = np.zeros((L, L))

            df['wt_type'] = df['aa_wt'].apply(lambda x: str(AA_TYPES_IN_ORDER.index(AA_TO_AA_TYPE[x])))
            df['mt_type'] = df['aa_mut'].apply(lambda x: str(AA_TYPES_IN_ORDER.index(AA_TO_AA_TYPE[x])))
            df['wtmt_type'] = df['wt_type'] + df['mt_type']
            
            # split into wtmt groups, compute auroc
            for wtmt in df['wtmt_type'].unique():
                df_wtmt = df[df['wtmt_type'] == wtmt]
                try:
                    matrix_auroc[int(wtmt[0]), int(wtmt[1])] = roc_auc_score(df_wtmt['true_stabilizing'], df_wtmt[pred_column])
                    matrix_f1[int(wtmt[0]), int(wtmt[1])] = f1_score(df_wtmt['true_stabilizing'], df_wtmt['predicted_stabilizing'])
                except:
                    matrix_auroc[int(wtmt[0]), int(wtmt[1])] = np.nan
                matrix_all[int(wtmt[0]), int(wtmt[1])] = len(df_wtmt)
            
            marginal_x_auroc = np.full(L, np.nan)
            marginal_x_f1 = np.full(L, np.nan)
            marginal_y_auroc = np.full(L, np.nan)
            marginal_y_f1 = np.full(L, np.nan)
            denom_x = np.zeros(L)
            denom_y = np.zeros(L)

            for wt in df['wt_type'].unique():
                df_wt = df[df['wt_type'] == wt]
                try:
                    marginal_y_auroc[int(wt)] = roc_auc_score(df_wt['true_stabilizing'], df_wt[pred_column])
                    marginal_y_f1[int(wt)] = f1_score(df_wt['true_stabilizing'], df_wt['predicted_stabilizing'])
                except:
                    marginal_y_auroc[int(wt)] = np.nan
                denom_y[int(wt)] = len(df_wt)
            
            for mt in df['mt_type'].unique():
                df_mt = df[df['mt_type'] == mt]
                try:
                    marginal_x_auroc[int(mt)] = roc_auc_score(df_mt['true_stabilizing'], df_mt[pred_column])
                    marginal_x_f1[int(mt)] = f1_score(df_mt['true_stabilizing'], df_mt['predicted_stabilizing'])
                except Exception as e:
                    marginal_x_auroc[int(mt)] = np.nan
                    print(e)
                denom_x[int(mt)] = len(df_mt)
            
            make_plot_bucketed(matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y, AA_TYPES_IN_ORDER, 'auroc', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_type')
            make_plot_bucketed(matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y, AA_TYPES_IN_ORDER, 'f1-score', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_type')




            ## make gridplot / heatmap bucketed by amino-acid size
            # make a matrix of size LxL, where each entry is the proportion of correctly predicted stabilizing mutations for that site

            L = len(SIZE_BUCKETS_IN_ORDER)
            matrix_true_pos = np.zeros((L, L))
            matrix_pred_pos = np.zeros((L, L))
            matrix_true_and_pred_pos = np.zeros((L, L))

            for i, row in df.iterrows():
                ol_wt, ol_mut = row['aa_wt'], row['aa_mut']
                ind_wt, ind_mut = SIZE_BUCKETS_IN_ORDER.index(AA_TO_SIZE_BUCKET[ol_wt]), SIZE_BUCKETS_IN_ORDER.index(AA_TO_SIZE_BUCKET[ol_mut])

                matrix_true_pos[ind_wt, ind_mut] += row['true_stabilizing']
                matrix_pred_pos[ind_wt, ind_mut] += row['predicted_stabilizing']
                matrix_true_and_pred_pos[ind_wt, ind_mut] += row['true_stabilizing'] and row['predicted_stabilizing']
            
            matrix_recall = matrix_true_and_pred_pos / matrix_true_pos
            matrix_precision = matrix_true_and_pred_pos / matrix_pred_pos

            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_true_pos, axis=0)
            denom_y = np.nansum(matrix_true_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot_bucketed(matrix_recall, marginal_x, marginal_y, matrix_true_pos, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'recall', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')


            num_x = np.nansum(matrix_true_and_pred_pos, axis=0)
            num_y = np.nansum(matrix_true_and_pred_pos, axis=1)
            denom_x = np.nansum(matrix_pred_pos, axis=0)
            denom_y = np.nansum(matrix_pred_pos, axis=1)
            marginal_x = num_x / denom_x
            marginal_y = num_y / denom_y
            make_plot_bucketed(matrix_precision, marginal_x, marginal_y, matrix_pred_pos, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'precision', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')


            matrix_auroc = np.full((L, L), np.nan)
            matrix_f1 = np.full((L, L), np.nan)
            matrix_all = np.zeros((L, L))
            df['wt_size'] = df['aa_wt'].apply(lambda x: str(SIZE_BUCKETS_IN_ORDER.index(AA_TO_SIZE_BUCKET[x])))
            df['mt_size'] = df['aa_mut'].apply(lambda x: str(SIZE_BUCKETS_IN_ORDER.index(AA_TO_SIZE_BUCKET[x])))
            df['wtmt_size'] = df['wt_size'] + df['mt_size']
            
            # split into wtmt groups, compute auroc
            for wtmt in df['wtmt_size'].unique():
                df_wtmt = df[df['wtmt_size'] == wtmt]
                try:
                    matrix_auroc[int(wtmt[0]), int(wtmt[1])] = roc_auc_score(df_wtmt['true_stabilizing'], df_wtmt[pred_column])
                    matrix_f1[int(wtmt[0]), int(wtmt[1])] = f1_score(df_wtmt['true_stabilizing'], df_wtmt['predicted_stabilizing'])
                except:
                    matrix_auroc[int(wtmt[0]), int(wtmt[1])] = np.nan
                matrix_all[int(wtmt[0]), int(wtmt[1])] = len(df_wtmt)
            
            marginal_x_auroc = np.full(L, np.nan)
            marginal_x_f1 = np.full(L, np.nan)
            marginal_y_auroc = np.full(L, np.nan)
            marginal_y_f1 = np.full(L, np.nan)
            denom_x = np.zeros(L)
            denom_y = np.zeros(L)

            for wt in df['wt_size'].unique():
                df_wt = df[df['wt_size'] == wt]
                try:
                    marginal_y_auroc[int(wt)] = roc_auc_score(df_wt['true_stabilizing'], df_wt[pred_column])
                    marginal_y_f1[int(wt)] = f1_score(df_wt['true_stabilizing'], df_wt['predicted_stabilizing'])
                except:
                    marginal_y_auroc[int(wt)] = np.nan
                denom_y[int(wt)] = len(df_wt)
            
            for mt in df['mt_size'].unique():
                df_mt = df[df['mt_size'] == mt]
                try:
                    marginal_x_auroc[int(mt)] = roc_auc_score(df_mt['true_stabilizing'], df_mt[pred_column])
                    marginal_x_f1[int(mt)] = f1_score(df_mt['true_stabilizing'], df_mt['predicted_stabilizing'])
                except Exception as e:
                    marginal_x_auroc[int(mt)] = np.nan
                    print(e)
                denom_x[int(mt)] = len(df_mt)
            
            make_plot_bucketed(matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'auroc', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')
            make_plot_bucketed(matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'f1-score', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')



