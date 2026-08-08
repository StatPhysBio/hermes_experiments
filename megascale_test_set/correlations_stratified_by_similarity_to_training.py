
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
    args = parser.parse_args()

    pdb_column = 'pdbid'
    chain_column = 'chainid'
    mutation_column = 'variant'
    target_column = 'score'

    def assign_tier(row, evalue_thresh=0.05):
        # if row["evalue"] > evalue_thresh:
        #     return "no detectable homolog"
        # el
        if row["seq_id_modeq"] >= 80:
            return "close homolog (>80%)"
        elif row["seq_id_modeq"] >= 40:
            return "medium homolog (40-80%)"
        else:
            return "remote homolog (<40%)"

    def assign_coarse_tier(row, evalue_thresh=0.05):
        if row["seq_id_modeq"] >= 50:
            return "close homolog (>50%)"
        else:
            return "remote homolog (<50%)"
    

    correlations = {}

    for annot_name, path_annot in [('casp12', '../megascale_on_casp12__highest_sim_hits.csv'),
                                   ('distillation', '../megascale_on_distillation__highest_sim_hits.csv'),
                                   ('proteinmpnn', '../megascale_on_proteinmpnn__highest_sim_hits.csv'),
                                   ('casp12_and_proteinmpnn', None)]:
        
        blastp_name = f'blastp_on_{annot_name}'
        correlations[blastp_name] = {}

        df, directory, df_path, pred_column = get_model_df_and_dir_and_pred_column(args.model_version)

        if annot_name == 'casp12_and_proteinmpnn':

            ## conjure up joint similarity tiers

            df_annot_casp12 = pd.read_csv('../megascale_on_casp12__highest_sim_hits.csv')
            df_annot_proteinmpnn = pd.read_csv('../megascale_on_proteinmpnn__highest_sim_hits.csv')

            df_annot_casp12["sim_tier_casp12"] = df_annot_casp12.apply(assign_tier, axis=1)
            df_annot_proteinmpnn["sim_tier_proteinmpnn"] = df_annot_proteinmpnn.apply(assign_tier, axis=1)

            df_annot = pd.merge(df_annot_casp12, df_annot_proteinmpnn, on="qseqid")

            def assign_joint_tier(row):
                if row['sim_tier_casp12'] in {"remote homolog (<40%)"} and row['sim_tier_proteinmpnn'] in {"remote homolog (<40%)"}:
                    return "remote homolog (<40%)"
                elif row['sim_tier_casp12'] in {"close homolog (>80%)"} and row['sim_tier_proteinmpnn'] in {"close homolog (>80%)"}:
                    return "close homolog (>80%)"
                else:
                    return "different or medium tiers"

            df_annot["sim_tier"] = df_annot.apply(assign_joint_tier, axis=1)
            df_annot["coarse_sim_tier"] = df_annot["sim_tier"]
        
        else:
        
            df_annot = pd.read_csv(path_annot)
            df_annot["sim_tier"] = df_annot.apply(assign_tier, axis=1)
            df_annot["coarse_sim_tier"] = df_annot.apply(assign_coarse_tier, axis=1)


        df_annot = df_annot.loc[:, ["qseqid", "sim_tier", "coarse_sim_tier"]]
        df_annot = df_annot.rename(columns={'qseqid': 'pdbid'})

        df = pd.merge(df, df_annot, on=['pdbid'], how='inner')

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

        # split by sim_tier
        for sim_tier in df['sim_tier'].unique():

            mask = df['sim_tier'] == sim_tier

            correlations[blastp_name][sim_tier] = {
                'pearson': (pearsonr(experimental_scores[mask], predicted_scores[mask])[0], pearsonr(experimental_scores[mask], predicted_scores[mask])[1]),
                'spearman': (spearmanr(experimental_scores[mask], predicted_scores[mask])[0], spearmanr(experimental_scores[mask], predicted_scores[mask])[1]),
                'precision': precision_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'recall': recall_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'f1_score': f1_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'auroc': roc_auc_score(experimental_stabilizing[mask], predicted_scores[mask]),
                'accuracy': accuracy_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'count': len(experimental_scores[mask]),
                'num_structures': len(np.unique(pdbids[mask])),
                'num_stabilizing': int(np.sum(experimental_stabilizing[mask])),
                'num_destabilizing': len(experimental_scores[mask]) - int(np.sum(experimental_stabilizing[mask]))
            }

        # split by coarse_sim_tier
        correlations[blastp_name + "_coarse"] = {}
        for coarse_sim_tier in df['coarse_sim_tier'].unique():

            mask = df['coarse_sim_tier'] == coarse_sim_tier

            correlations[blastp_name + "_coarse"][coarse_sim_tier] = {
                'pearson': (pearsonr(experimental_scores[mask], predicted_scores[mask])[0], pearsonr(experimental_scores[mask], predicted_scores[mask])[1]),
                'spearman': (spearmanr(experimental_scores[mask], predicted_scores[mask])[0], spearmanr(experimental_scores[mask], predicted_scores[mask])[1]),
                'precision': precision_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'recall': recall_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
                'f1_score': f1_score(experimental_stabilizing[mask], predicted_stabilizing[mask]),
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
            'f1_score': f1_score(experimental_stabilizing, predicted_stabilizing),
            'auroc': roc_auc_score(experimental_stabilizing, predicted_scores),
            'accuracy': accuracy_score(experimental_stabilizing, predicted_stabilizing),
            'count': len(experimental_scores),
            'num_structures': len(np.unique(pdbids)),
            'num_stabilizing': int(np.sum(experimental_stabilizing)),
            'num_destabilizing': len(experimental_scores) - int(np.sum(experimental_stabilizing))
        }
    
    # save correlations
    with open(df_path.replace('.csv', '_correlations_stratified_by_similarity.json'), 'w') as f:
            json.dump(correlations, f, indent=4)





