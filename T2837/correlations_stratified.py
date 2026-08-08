
import os
from glob import glob
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score

from utils import get_model_df_and_dir_and_pred_column, get_avg_pred_matrix

import argparse

def center_fermi_transform(y: np.ndarray, beta: float = 0.4, alpha: float = 3.0) -> np.ndarray:
    zero_value = 1 / (1 + np.exp(beta*alpha))
    return y - zero_value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_version', type=str, required=True)
    parser.add_argument('--normalize_by_average_prediction', type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    df, directory, df_path, orig_pred_column = get_model_df_and_dir_and_pred_column(args.model_version)

    pdb_column = 'pdbid'
    chain_column = 'chainid'
    mutation_column = 'variant'
    target_column = 'score'


    if args.normalize_by_average_prediction:
        avg_matrix_df = get_avg_pred_matrix(args.model_version)
        avg_preds = []
        for i, row, in df.iterrows():
            variant = row['variant']
            aa_wt = variant[0]
            aa_mt = variant[-1]
            avg_preds.append(avg_matrix_df.loc[aa_wt, aa_mt])
        df[orig_pred_column + '__average'] = avg_preds
        pred_column = orig_pred_column + '__minus_its_average'
        df[pred_column] = df[orig_pred_column] - df[orig_pred_column + '__average']
        df.to_csv(df_path)
    else:
        pred_column = orig_pred_column


    # df = pd.read_csv(f'./{args.output_dir}/{args.model_version}/{args.system_name}_ddg_experimental-{model_version_in_filename}-use_mt_structure={args.use_mt_structure}.csv')
    df_with_annotations = pd.read_csv(f'structural_info.csv')
    df_with_annotations = df_with_annotations.rename(columns={'pdb': 'pdbid', 'chain': 'chainid'})

    df['resname'] = df['variant'].apply(lambda x: x[0])

    # merge the two dataframes
    df = pd.merge(df, df_with_annotations, on=['pdbid', 'chainid', 'resname'], how='inner')

    experimental_scores = df['score'].values
    predicted_scores = df[pred_column].values
    pdbids = df['pdbid'].values
    chainids = df['chainid'].values
    variants = df['variant'].values

    mask = np.logical_and(~np.isnan(experimental_scores), ~np.isnan(predicted_scores))
    print(f'Num NaN values: {np.sum(~mask)}/{mask.shape[0]}')
    experimental_scores = experimental_scores[mask]
    predicted_scores = predicted_scores[mask]
    pdbids = pdbids[mask]
    chainids = chainids[mask]
    variants = variants[mask]
    experimental_stabilizing = np.array([1 if exp_score <= 0 else 0 for exp_score in experimental_scores])
    predicted_stabilizing = np.array([1 if pred_score >= 0 else 0 for pred_score in predicted_scores])
    sasa = df['sasa'].values[mask]
    sec_struc = df['sec_struc'].values[mask]


    # make strata
    masks = []
    masks.append(('surface', sasa >= 3))
    masks.append(('in-between', np.logical_and(sasa > 1, sasa < 3)))
    masks.append(('core', sasa <= 1))
    masks.append(('alpha-helix', sec_struc == 'H'))
    masks.append(('beta-sheet', sec_struc == 'E'))
    masks.append(('loop', sec_struc == 'L'))

    hydrophobic_aas = ['A', 'V', 'I', 'L', 'M', 'F', 'Y', 'W']
    hydrophilic_aas = ['R', 'N', 'D', 'Q', 'E', 'K', 'S', 'T', 'H', 'C', 'G']
    masks.append(('hydrophobic-to-hydrophobic', np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool)))
    masks.append(('hydrophobic-to-hydrophilic', np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool)))
    masks.append(('hydrophilic-to-hydrophobic', np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool)))
    masks.append(('hydrophilic-to-hydrophilic', np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool)))

    # mix core vs surface with hydrophobic vs hydrophilic
    masks.append(('core-hydrophobic-to-hydrophobic', np.logical_and(sasa <= 1, np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('core-hydrophobic-to-hydrophilic', np.logical_and(sasa <= 1, np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('core-hydrophilic-to-hydrophobic', np.logical_and(sasa <= 1, np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('core-hydrophilic-to-hydrophilic', np.logical_and(sasa <= 1, np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('surface-hydrophobic-to-hydrophobic', np.logical_and(sasa >= 3, np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('surface-hydrophobic-to-hydrophilic', np.logical_and(sasa >= 3, np.array([1 if (var[0] in hydrophobic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('surface-hydrophilic-to-hydrophobic', np.logical_and(sasa >= 3, np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophobic_aas) else 0 for var in variants]).astype(bool))))
    masks.append(('surface-hydrophilic-to-hydrophilic', np.logical_and(sasa >= 3, np.array([1 if (var[0] in hydrophilic_aas and var[-1] in hydrophilic_aas) else 0 for var in variants]).astype(bool))))

    # calculate correlations
    correlations = {}

    # split by stratification
    for name, mask in masks:
        correlations[name] = {
            'pearson': (pearsonr(experimental_scores[mask], predicted_scores[mask])[0], pearsonr(experimental_scores[mask], predicted_scores[mask])[1]),
            'spearman': (spearmanr(experimental_scores[mask], predicted_scores[mask])[0], spearmanr(experimental_scores[mask], predicted_scores[mask])[1]),
            'precision': precision_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
            'recall': recall_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
            'f1-score': f1_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
            'auroc': roc_auc_score(experimental_stabilizing[mask], predicted_scores[mask]),
            'accuracy': accuracy_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
            'count': len(experimental_scores[mask]),
            'num_structures': len(np.unique(pdbids[mask])),
            'num_stabilizing': int(np.sum(experimental_stabilizing[mask])),
            'num_destabilizing': len(experimental_scores[mask]) - int(np.sum(experimental_stabilizing[mask]))
        }
    
    # add overall correlation
    correlations['overall'] = {
        'pearson': (pearsonr(experimental_scores, predicted_scores)[0], pearsonr(experimental_scores, predicted_scores)[1]),
        'spearman': (spearmanr(experimental_scores, predicted_scores)[0], spearmanr(experimental_scores, predicted_scores)[1]),
        'precision': precision_score(experimental_stabilizing, predicted_stabilizing),
        'recall': recall_score(experimental_stabilizing, predicted_stabilizing),
        'auroc': roc_auc_score(experimental_stabilizing, predicted_scores),
        'accuracy': accuracy_score(experimental_stabilizing, predicted_stabilizing),
        'count': len(experimental_scores),
        'num_structures': len(np.unique(pdbids)),
        'num_stabilizing': int(np.sum(experimental_stabilizing)),
        'num_destabilizing': len(experimental_scores) - int(np.sum(experimental_stabilizing))
    }
    
    # save correlations
    if args.normalize_by_average_prediction:
        with open(df_path.replace('.csv', '_correlations_stratified_normalized_by_average_prediction.json'), 'w') as f:
            json.dump(correlations, f, indent=4)
    else:
        with open(df_path.replace('.csv', '_correlations_stratified.json'), 'w') as f:
            json.dump(correlations, f, indent=4)





