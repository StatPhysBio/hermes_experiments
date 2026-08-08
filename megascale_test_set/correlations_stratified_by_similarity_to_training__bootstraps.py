
import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score, f1_score

from utils import get_model_df_and_dir_and_pred_column

import argparse


def center_fermi_transform(y: np.ndarray, beta: float = 0.4, alpha: float = 3.0) -> np.ndarray:
    zero_value = 1 / (1 + np.exp(beta * alpha))
    return y - zero_value


def compute_metrics(exp_scores: np.ndarray, pred_scores: np.ndarray) -> dict:
    exp_stab = (exp_scores <= 0).astype(int)
    pred_stab = (pred_scores >= 0).astype(int)
    return {
        'pearson': float(pearsonr(exp_scores, pred_scores)[0]),
        'spearman': float(spearmanr(exp_scores, pred_scores)[0]),
        'precision': float(precision_score(exp_stab, pred_stab, zero_division=0)),
        'recall': float(recall_score(exp_stab, pred_stab, zero_division=0)),
        'f1_score': float(f1_score(exp_stab, pred_stab, zero_division=0)),
        'auroc': float(roc_auc_score(exp_stab, pred_scores)),
        'accuracy': float(accuracy_score(exp_stab, pred_stab)),
    }


def bootstrap_metrics(
    exp_scores: np.ndarray,
    pred_scores: np.ndarray,
    pdbids: np.ndarray,
    n_bootstraps: int = 100,
    rng: np.random.Generator = None,
) -> dict:
    """
    Run bootstrap replicates and return all per-replicate metric values.

    Sampling is at the protein (pdbid) level with replacement. Mutations from
    the resulting pool are then drawn to match the original mutation count exactly:
      - pool >= n_muts → sample without replacement
      - pool <  n_muts → sample with replacement (rare edge case for tiny tiers)

    Returns a dict mapping each metric name to a list of n_bootstraps floats,
    plus a 'n_valid_bootstraps' count (failed replicates are skipped).
    """
    if rng is None:
        rng = np.random.default_rng()

    unique_proteins = np.unique(pdbids)
    n_proteins = len(unique_proteins)
    n_muts = len(exp_scores)

    protein_to_indices = {p: np.where(pdbids == p)[0] for p in unique_proteins}

    all_metrics: list[dict] = []
    for _ in range(n_bootstraps):
        # 1. Sample proteins with replacement
        sampled_proteins = rng.choice(unique_proteins, size=n_proteins, replace=True)

        # 2. Collect mutation indices from each sampled protein
        pool = np.concatenate([protein_to_indices[p] for p in sampled_proteins])

        # 3. Draw exactly n_muts from the pool
        if len(pool) >= n_muts:
            chosen = rng.choice(pool, size=n_muts, replace=False)
        else:
            chosen = rng.choice(pool, size=n_muts, replace=True)

        try:
            all_metrics.append(compute_metrics(exp_scores[chosen], pred_scores[chosen]))
        except Exception:
            # Skip degenerate samples (e.g. all one class → AUROC undefined)
            continue

    if not all_metrics:
        return {'n_valid_bootstraps': 0}

    # Transpose list-of-dicts → dict-of-lists
    result: dict = {metric: [m[metric] for m in all_metrics] for metric in all_metrics[0]}
    result['n_valid_bootstraps'] = len(all_metrics)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_version', type=str, required=True)
    parser.add_argument('--n_bootstraps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    def assign_tier(row):
        if row["seq_id_modeq"] >= 80:
            return "close homolog (>80%)"
        elif row["seq_id_modeq"] >= 40:
            return "medium homolog (40-80%)"
        else:
            return "remote homolog (<40%)"

    def assign_coarse_tier(row):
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

        # NaN filtering — work entirely from the filtered frame to avoid index mismatches
        nan_mask = np.logical_and(~np.isnan(df['score'].values), ~np.isnan(df[pred_column].values))
        print(f'[{annot_name}] Num NaN values: {np.sum(~nan_mask)}/{nan_mask.shape[0]}')
        df_clean = df[nan_mask].reset_index(drop=True)

        exp_all = df_clean['score'].values
        pred_all = df_clean[pred_column].values
        pdbids_all = df_clean['pdbid'].values
        sim_tiers_all = df_clean['sim_tier'].values
        coarse_tiers_all = df_clean['coarse_sim_tier'].values

        # Bootstrap by fine sim_tier
        for sim_tier in np.unique(sim_tiers_all):
            mask = sim_tiers_all == sim_tier
            exp_tier = exp_all[mask]
            pred_tier = pred_all[mask]
            pdbids_tier = pdbids_all[mask]

            print(f'  [{annot_name}] {sim_tier}: {len(exp_tier)} mutations, '
                  f'{len(np.unique(pdbids_tier))} proteins — bootstrapping ({args.n_bootstraps} samples)...')

            boot = bootstrap_metrics(exp_tier, pred_tier, pdbids_tier,
                                     n_bootstraps=args.n_bootstraps, rng=rng)
            correlations[blastp_name][sim_tier] = {
                **boot,
                'count': int(len(exp_tier)),
                'num_structures': int(len(np.unique(pdbids_tier))),
            }

        # Bootstrap by coarse sim_tier
        correlations[blastp_name + "_coarse"] = {}
        for coarse_sim_tier in np.unique(coarse_tiers_all):
            mask = coarse_tiers_all == coarse_sim_tier
            exp_tier = exp_all[mask]
            pred_tier = pred_all[mask]
            pdbids_tier = pdbids_all[mask]

            print(f'  [{annot_name}] coarse/{coarse_sim_tier}: {len(exp_tier)} mutations, '
                  f'{len(np.unique(pdbids_tier))} proteins — bootstrapping ({args.n_bootstraps} samples)...')

            boot = bootstrap_metrics(exp_tier, pred_tier, pdbids_tier,
                                     n_bootstraps=args.n_bootstraps, rng=rng)
            correlations[blastp_name + "_coarse"][coarse_sim_tier] = {
                **boot,
                'count': int(len(exp_tier)),
                'num_structures': int(len(np.unique(pdbids_tier))),
            }

        # Overall bootstrap (all tiers combined, for this annot)
        print(f'  [{annot_name}] overall: {len(exp_all)} mutations — bootstrapping ({args.n_bootstraps} samples)...')
        boot = bootstrap_metrics(exp_all, pred_all, pdbids_all,
                                 n_bootstraps=args.n_bootstraps, rng=rng)
        correlations['overall'] = {
            **boot,
            'count': int(len(exp_all)),
            'num_structures': int(len(np.unique(pdbids_all))),
        }

    out_path = df_path.replace('.csv', '_correlations_stratified_by_similarity__bootstraps.json')
    with open(out_path, 'w') as f:
        json.dump(correlations, f, indent=4)
    print(f'Saved to {out_path}')
