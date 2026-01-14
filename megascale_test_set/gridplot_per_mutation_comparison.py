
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

import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['figure.facecolor'] = 'white'

# from hermes.utils.protein_naming import ol_to_ind_size, ind_to_ol_size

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


def make_plot_bucketed(bucket_labels, matrix, marginal_x, marginal_y, name, prediction_version, model,
                        cmap=None, vmin=0, vmax=1):

    L = len(bucket_labels)

    textcolor_condition = lambda x: abs(x - (vmax - vmin)) > 0.5
        
    fontsize = 30

    # Define grid for plotting
    fig = plt.figure(figsize=(8, 8), constrained_layout=True)
    if L == 5:
        gs = fig.add_gridspec(2, 2, width_ratios=(5, 1), height_ratios=(1, 5), hspace=0.08, wspace=0.08)
    elif L == 3:
        gs = fig.add_gridspec(2, 2, width_ratios=(3, 1), height_ratios=(1, 3), hspace=0.08, wspace=0.08)

    # Heatmap (Joint Distribution)
    ax_joint = fig.add_subplot(gs[1, 0])

    ax_joint.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
    # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    for i in range(L):
        for j in range(L):
            plt.text(j, i, '%.2f' % (matrix[i, j]), ha='center', va='center', color='black' if textcolor_condition(matrix[i, j]) else 'white', fontsize=fontsize-3)

    # plt.colorbar()
    # ax_joint.set_title(f'{model} {prediction_version} - {name}')
    ax_joint.set_xticks(np.arange(L), bucket_labels, fontsize=fontsize-3, rotation=45)
    ax_joint.set_yticks(np.arange(L), bucket_labels, fontsize=fontsize-3)
    ax_joint.set_xlabel('mutant amino-acid', fontsize=fontsize)
    ax_joint.set_ylabel('wild-type amino-acid', fontsize=fontsize)
    ax_joint.tick_params(axis='both', which='both', length=0)


    # Marginal heatmap - Top (X-axis)
    ax_marg_x = fig.add_subplot(gs[0, 0])
    ax_marg_x.imshow(marginal_x.reshape(1, L), cmap=cmap, vmin=vmin, vmax=vmax)
    # ax_marg_x.set_xticks(np.arange(L), bucket_labels, fontsize=fontsize-3)
    ax_marg_x.set_xticks([])
    ax_marg_x.set_yticks([])
    # ax_marg_x.set_title(f'{name} for {MODEL_TO_PRETTY_NAME[model]}', fontsize=fontsize)

    # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    for i in range(L):
        plt.text(i, 0, '%.2f' % (marginal_x[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_x[i]) else 'white', fontsize=fontsize-3)
    
    # Marginal heatmap - Right (Y-axis)
    ax_marg_y = fig.add_subplot(gs[1, 1])
    ax_marg_y.imshow(marginal_y.reshape(L, 1), cmap=cmap, vmin=vmin, vmax=vmax)
    ax_marg_y.set_xticks([])
    ax_marg_y.set_yticks([])
    # ax_marg_y.set_yticks(np.arange(L), bucket_labels, fontsize=fontsize-3)

    # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    for i in range(L):
        plt.text(0, i, '%.2f' % (marginal_y[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_y[i]) else 'white', fontsize=fontsize-3)

    # if L == 3:
    #     plt.subplots_adjust(left=0.2, right=0.95, top=0.95, bottom=0.2)
    # elif L == 5:
    #     plt.subplots_adjust(left=0.25, right=0.95, top=0.95, bottom=0.25)

    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.png'))
    plt.savefig(os.path.join(output_dir, f'{model}_{prediction_version}_gridplot_{name}.pdf'))
    plt.close()

    # make colorbar of reds from 0 to 1, in its own figure
    fig = plt.figure(figsize=(1, 8))
    ax = fig.add_subplot(111)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax)), cax=ax, orientation='vertical')
    ax.tick_params(labelsize=fontsize-2)
    # plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}_{prediction_version}.png'))
    plt.savefig(os.path.join(output_dir, f'colorbar_{name}_{prediction_version}.pdf'))
    plt.close()


def make_plot(matrix, marginal_x, marginal_y, matrix_denom, denom_x, denom_y, name, prediction_version, model,
              cmap=None, vmin=0, vmax=1):

    if cmap is None:
        if name == 'auroc':
            cmap = 'coolwarm'
            textcolor_condition = lambda x: abs(x - 0.5) < 0.3
        else:
            cmap = 'Reds'
            textcolor_condition = lambda x: x < 0.6
    else:
        textcolor_condition = lambda x: abs(x - (vmax - vmin)) < 0.3 # assuming coolwarm
    
    aminoacids_in_order = [ind_to_ol_property[i] for i in range(20)]
        
    plt.figure(figsize=(10, 10))

    fontsize = 20

    # Define grid for plotting
    fig = plt.figure(figsize=(8, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=(5, 0.5), height_ratios=(0.5, 5), hspace=0.05, wspace=0.05)

    # Heatmap (Joint Distribution)
    ax_joint = fig.add_subplot(gs[1, 0])

    ax_joint.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
    # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(20):
    #     for j in range(20):
    #         plt.text(j, i, int(matrix_denom[i, j]), ha='center', va='center', color='black' if textcolor_condition(matrix[i, j]) else 'white', fontsize=9)

    # plt.colorbar()
    # ax_joint.set_title(f'{model} {prediction_version} - {name}')
    ax_joint.set_xticks(np.arange(20), aminoacids_in_order, fontsize=fontsize-2)
    ax_joint.set_yticks(np.arange(20), aminoacids_in_order, fontsize=fontsize-2)
    for aa_i, aa in enumerate(aminoacids_in_order):
        plt.setp(ax_joint.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        plt.setp(ax_joint.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
    ax_joint.set_xlabel('mutant amino-acid', fontsize=fontsize+5)
    ax_joint.set_ylabel('wild-type amino-acid', fontsize=fontsize+5)


    # Marginal heatmap - Top (X-axis)
    ax_marg_x = fig.add_subplot(gs[0, 0])
    ax_marg_x.imshow(marginal_x.reshape(1, 20), cmap=cmap, vmin=vmin, vmax=vmax)
    ax_marg_x.set_xticks(np.arange(20), aminoacids_in_order, fontsize=fontsize-2)
    for aa_i, aa in enumerate(aminoacids_in_order):
        plt.setp(ax_marg_x.get_xticklabels()[aa_i], color=AA_TO_COLOR[aa])
        # plt.setp(ax_marg_x.get_yticklabels()[aa_i], color=AA_TO_COLOR[aa])
    ax_marg_x.set_yticks([])
    # ax_marg_x.set_title(f'{name} for {model}, {prediction_version}', fontsize=fontsize)

    # # put number of stabilizing mutations in the heatmap cells, color the text based upon the background color
    # for i in range(20):
    #     plt.text(i, 0, int(denom_x[i]), ha='center', va='center', color='black' if textcolor_condition(marginal_x[i]) else 'white', fontsize=8)
    
    # Marginal heatmap - Right (Y-axis)
    ax_marg_y = fig.add_subplot(gs[1, 1])
    ax_marg_y.imshow(marginal_y.reshape(20, 1), cmap=cmap, vmin=vmin, vmax=vmax)
    ax_marg_y.set_xticks([])
    ax_marg_y.set_yticks(np.arange(20), aminoacids_in_order, fontsize=fontsize-2)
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
    fig = plt.figure(figsize=(8, 1.2))
    ax = fig.add_subplot(111)
    ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax)), cax=ax, orientation='horizontal', ticks=ticks)
    ax.tick_params(labelsize=fontsize+2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'colorbar_{model}_{name}.png'))
    plt.savefig(os.path.join(output_dir, f'colorbar_{model}_{name}.pdf'))
    plt.close()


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



def get_recall_and_precision_grids(df):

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

    num_recall_x = np.nansum(matrix_true_and_pred_pos, axis=0)
    num_recall_y = np.nansum(matrix_true_and_pred_pos, axis=1)
    denom_recall_x = np.nansum(matrix_true_pos, axis=0)
    denom_recall_y = np.nansum(matrix_true_pos, axis=1)
    marginal_recall_x = num_recall_x / denom_recall_x
    marginal_recall_y = num_recall_y / denom_recall_y

    num_precision_x = np.nansum(matrix_true_and_pred_pos, axis=0)
    num_precision_y = np.nansum(matrix_true_and_pred_pos, axis=1)
    denom_precision_x = np.nansum(matrix_pred_pos, axis=0)
    denom_precision_y = np.nansum(matrix_pred_pos, axis=1)
    marginal_precision_x = num_precision_x / denom_precision_x
    marginal_precision_y = num_precision_y / denom_precision_y

    return (matrix_recall, marginal_recall_x, marginal_recall_y, matrix_true_pos, denom_recall_x, denom_recall_y), (matrix_precision, marginal_precision_x, marginal_precision_y, matrix_pred_pos, denom_precision_x, denom_precision_y)


def get_auroc_and_f1_grids(df, pred_column):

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
    
    return (matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y), (matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y)


def get_recall_and_precision_grids__bucketed_by_size(df):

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

        num_recall_x = np.nansum(matrix_true_and_pred_pos, axis=0)
        num_recall_y = np.nansum(matrix_true_and_pred_pos, axis=1)
        denom_recall_x = np.nansum(matrix_true_pos, axis=0)
        denom_recall_y = np.nansum(matrix_true_pos, axis=1)
        marginal_recall_x = num_recall_x / denom_recall_x
        marginal_recall_y = num_recall_y / denom_recall_y
        # make_plot_bucketed(matrix_recall, marginal_x, marginal_y, matrix_true_pos, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'recall', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')


        num_precision_x = np.nansum(matrix_true_and_pred_pos, axis=0)
        num_precision_y = np.nansum(matrix_true_and_pred_pos, axis=1)
        denom_precision_x = np.nansum(matrix_pred_pos, axis=0)
        denom_precision_y = np.nansum(matrix_pred_pos, axis=1)
        marginal_precision_x = num_precision_x / denom_precision_x
        marginal_precision_y = num_precision_y / denom_precision_y
        # make_plot_bucketed(matrix_precision, marginal_x, marginal_y, matrix_pred_pos, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'precision', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')

        return (matrix_recall, marginal_recall_x, marginal_recall_y, matrix_true_pos, denom_recall_x, denom_recall_y), (matrix_precision, marginal_precision_x, marginal_precision_y, matrix_pred_pos, denom_precision_x, denom_precision_y)


def get_auroc_and_f1_grids__bucketed_by_size(df, pred_column):
        
    L = len(SIZE_BUCKETS_IN_ORDER)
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
    
    # make_plot_bucketed(matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'auroc', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')
    # make_plot_bucketed(matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y, SIZE_BUCKETS_IN_ORDER, 'f1-score', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size')

    return (matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y), (matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y)




import matplotlib.colors as mcolors

def create_custom_colormap(color1, color2, center_color="#F0F0F0", name="custom_diverging"):
    """Creates a custom diverging colormap with specified extreme colors and a light center."""
    cdict = {
        'red':   [(0.0, *mcolors.hex2color(color1)[0:1]*2),
                  (0.5, *mcolors.hex2color(center_color)[0:1]*2),
                  (1.0, *mcolors.hex2color(color2)[0:1]*2)],
        
        'green': [(0.0, *mcolors.hex2color(color1)[1:2]*2),
                  (0.5, *mcolors.hex2color(center_color)[1:2]*2),
                  (1.0, *mcolors.hex2color(color2)[1:2]*2)],
        
        'blue':  [(0.0, *mcolors.hex2color(color1)[2:3]*2),
                  (0.5, *mcolors.hex2color(center_color)[2:3]*2),
                  (1.0, *mcolors.hex2color(color2)[2:3]*2)]
    }

    return mcolors.LinearSegmentedColormap(name, cdict)


# models = ['hermes_py_000', 'hermes_py_050', 'hermes_py_000_ft_ros_ddg_st', 'hermes_py_050_ft_ros_ddg_st', 'proteinmpnn_v_48_002', 'proteinmpnn_v_48_030']

import matplotlib.cm as cm

color_list = cm.get_cmap('tab20').colors
# color_list = plt.get_cmap('tab20').colors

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

model_to_color = {
    'thermompnn': brown,
    'proteinmpnn_v_48_030': gray,

    'hermes_py_050': blue,
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': pink,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st': orange,
}

# model_to_color = {
#     # 'thermompnn': '#CC79A7',
#     # 'proteinmpnn_v_48_030': '#E69F00',

#     # 'hermes_py_050': '#0072B2',
#     # 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': '#009E73',
#     # 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': '#332288',
#     # 'hermes_py_050_ft_mega_thermompnn_ddg_st': '#D55E00',
# }


if __name__ == '__main__':

    output_dir = 'plots_grid_comparison_new'
    os.makedirs(output_dir, exist_ok=True)


    model_pairs = [
                ('proteinmpnn_v_48_030', 'hermes_py_050'),
                ('hermes_py_050', 'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0'),
                ('hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'),
                ('hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0', 'proteinmpnn_v_48_030'),
                ('hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050'),
                ('proteinmpnn_v_48_030', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'),
                ('hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st'),
                ('hermes_py_050_ft_mega_thermompnn_ddg_st', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st'),
                ('hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_mega_thermompnn_ddg_st', 'thermompnn'),
                ('thermompnn', 'hermes_py_050_ft_mega_thermompnn_ddg_st'),
                ]

    for neutral_ddg_cutoff in [0.0]: # 0.5]:

        assert neutral_ddg_cutoff >= 0
        neutral_ddg_cutoff_name = f'_neutral{str(neutral_ddg_cutoff).replace(".", "p")}'
        prediction_version = 'pos'

        for model_pair in model_pairs:

            df1, pred_column1 = get_model_df_and_pred_column(model_pair[0], neutral_ddg_cutoff)
            df2, pred_column2 = get_model_df_and_pred_column(model_pair[1], neutral_ddg_cutoff)

            cmap = create_custom_colormap(model_to_color[model_pair[0]], model_to_color[model_pair[1]])


            (matrix_recall_1, marginal_recall_x_1, marginal_recall_y_1, matrix_true_pos_1, denom_recall_x_1, denom_recall_y_1), (matrix_precision_1, marginal_precision_x_1, marginal_precision_y_1, matrix_pred_pos_1, denom_precision_x_1, denom_precision_y_1) = get_recall_and_precision_grids(df1)
            (matrix_recall_2, marginal_recall_x_2, marginal_recall_y_2, matrix_true_pos_2, denom_recall_x_2, denom_recall_y_2), (matrix_precision_2, marginal_precision_x_2, marginal_precision_y_2, matrix_pred_pos_2, denom_precision_x_2, denom_precision_y_2) = get_recall_and_precision_grids(df2)

            matrix_recall = matrix_recall_2 - matrix_recall_1
            matrix_precision = matrix_precision_2 - matrix_precision_1
            marginal_recall_x = marginal_recall_x_2 - marginal_recall_x_1
            marginal_recall_y = marginal_recall_y_2 - marginal_recall_y_1
            marginal_precision_x = marginal_precision_x_2 - marginal_precision_x_1
            marginal_precision_y = marginal_precision_y_2 - marginal_precision_y_1
            matrix_true_pos = matrix_true_pos_2 - matrix_true_pos_1
            matrix_pred_pos = matrix_pred_pos_2 - matrix_pred_pos_1
            denom_recall_x = denom_recall_x_2 - denom_recall_x_1
            denom_recall_y = denom_recall_y_2 - denom_recall_y_1
            denom_precision_x = denom_precision_x_2 - denom_precision_x_1
            denom_precision_y = denom_precision_y_2 - denom_precision_y_1

            make_plot(matrix_recall, marginal_recall_x, marginal_recall_y, matrix_true_pos, denom_recall_x, denom_recall_y, 'recall', prediction_version + neutral_ddg_cutoff_name, f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-1, vmax=1)
            make_plot(matrix_precision, marginal_precision_x, marginal_precision_y, matrix_pred_pos, denom_precision_x, denom_precision_y, 'precision', prediction_version + neutral_ddg_cutoff_name, f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-1, vmax=1)

            
            (matrix_auroc_1, marginal_x_auroc_1, marginal_y_auroc_1, matrix_all_1, denom_x_1, denom_y_1), (matrix_f1_1, marginal_x_f1_1, marginal_y_f1_1, matrix_all_1, denom_x_1, denom_y_1) = get_auroc_and_f1_grids(df1, pred_column1)
            (matrix_auroc_2, marginal_x_auroc_2, marginal_y_auroc_2, matrix_all_2, denom_x_2, denom_y_2), (matrix_f1_2, marginal_x_f1_2, marginal_y_f1_2, matrix_all_2, denom_x_2, denom_y_2) = get_auroc_and_f1_grids(df2, pred_column2)

            matrix_auroc = matrix_auroc_2 - matrix_auroc_1
            matrix_f1 = matrix_f1_2 - matrix_f1_1
            marginal_x_auroc = marginal_x_auroc_2 - marginal_x_auroc_1
            marginal_x_f1 = marginal_x_f1_2 - marginal_x_f1_1
            marginal_y_auroc = marginal_y_auroc_2 - marginal_y_auroc_1
            marginal_y_f1 = marginal_y_f1_2 - marginal_y_f1_1
            matrix_all = matrix_all_2 - matrix_all_1
            denom_x = denom_x_2 - denom_x_1
            denom_y = denom_y_2 - denom_y_1

            make_plot(matrix_auroc, marginal_x_auroc, marginal_y_auroc, matrix_all, denom_x, denom_y, 'auroc', prediction_version + neutral_ddg_cutoff_name, f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-1, vmax=1)
            make_plot(matrix_f1, marginal_x_f1, marginal_y_f1, matrix_all, denom_x, denom_y, 'f1-score', prediction_version + neutral_ddg_cutoff_name, f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-1, vmax=1)


            ## make gridplot / heatmap bucketed by amino-acid size
            # make a matrix of size LxL, where each entry is the proportion of correctly predicted stabilizing mutations for that site

            (matrix_recall_1, marginal_recall_x_1, marginal_recall_y_1, matrix_true_pos_1, denom_recall_x_1, denom_recall_y_1), (matrix_precision_1, marginal_precision_x_1, marginal_precision_y_1, matrix_pred_pos_1, denom_precision_x_1, denom_precision_y_1) = get_recall_and_precision_grids__bucketed_by_size(df1)
            (matrix_recall_2, marginal_recall_x_2, marginal_recall_y_2, matrix_true_pos_2, denom_recall_x_2, denom_recall_y_2), (matrix_precision_2, marginal_precision_x_2, marginal_precision_y_2, matrix_pred_pos_2, denom_precision_x_2, denom_precision_y_2) = get_recall_and_precision_grids__bucketed_by_size(df2)

            matrix_recall = matrix_recall_2 - matrix_recall_1
            matrix_precision = matrix_precision_2 - matrix_precision_1
            marginal_recall_x = marginal_recall_x_2 - marginal_recall_x_1
            marginal_recall_y = marginal_recall_y_2 - marginal_recall_y_1
            marginal_precision_x = marginal_precision_x_2 - marginal_precision_x_1
            marginal_precision_y = marginal_precision_y_2 - marginal_precision_y_1
            matrix_true_pos = matrix_true_pos_2 - matrix_true_pos_1
            matrix_pred_pos = matrix_pred_pos_2 - matrix_pred_pos_1
            denom_recall_x = denom_recall_x_2 - denom_recall_x_1
            denom_recall_y = denom_recall_y_2 - denom_recall_y_1
            denom_precision_x = denom_precision_x_2 - denom_precision_x_1
            denom_precision_y = denom_precision_y_2 - denom_precision_y_1

            make_plot_bucketed(SIZE_BUCKETS_IN_ORDER, matrix_recall, marginal_recall_x, marginal_recall_y, 'recall', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size', f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-0.5, vmax=0.5)
            make_plot_bucketed(SIZE_BUCKETS_IN_ORDER, matrix_precision, marginal_precision_x, marginal_precision_y, 'precision', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size', f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-0.5, vmax=0.5)


            (matrix_auroc_1, marginal_x_auroc_1, marginal_y_auroc_1, matrix_all_1, denom_x_1, denom_y_1), (matrix_f1_1, marginal_x_f1_1, marginal_y_f1_1, matrix_all_1, denom_x_1, denom_y_1) = get_auroc_and_f1_grids__bucketed_by_size(df1, pred_column1)
            (matrix_auroc_2, marginal_x_auroc_2, marginal_y_auroc_2, matrix_all_2, denom_x_2, denom_y_2), (matrix_f1_2, marginal_x_f1_2, marginal_y_f1_2, matrix_all_2, denom_x_2, denom_y_2) = get_auroc_and_f1_grids__bucketed_by_size(df2, pred_column2)

            matrix_auroc = matrix_auroc_2 - matrix_auroc_1
            matrix_f1 = matrix_f1_2 - matrix_f1_1
            marginal_x_auroc = marginal_x_auroc_2 - marginal_x_auroc_1
            marginal_x_f1 = marginal_x_f1_2 - marginal_x_f1_1
            marginal_y_auroc = marginal_y_auroc_2 - marginal_y_auroc_1
            marginal_y_f1 = marginal_y_f1_2 - marginal_y_f1_1
            matrix_all = matrix_all_2 - matrix_all_1
            denom_x = denom_x_2 - denom_x_1
            denom_y = denom_y_2 - denom_y_1

            make_plot_bucketed(SIZE_BUCKETS_IN_ORDER, matrix_auroc, marginal_x_auroc, marginal_y_auroc, 'auroc', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size', f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-0.5, vmax=0.5)
            make_plot_bucketed(SIZE_BUCKETS_IN_ORDER, matrix_f1, marginal_x_f1, marginal_y_f1, 'f1-score', prediction_version + neutral_ddg_cutoff_name + '__bucketed_by_aa_size', f'{model_pair[0]}_{model_pair[1]}', cmap=cmap, vmin=-0.5, vmax=0.5)


