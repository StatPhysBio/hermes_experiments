
'''

This script realizes two things:
1) stratifies results (correlations, classification metrics...) by similarity to pretraining data --> using only mutations where experimental data is available
2) stratifies the distribution of wild-type rank by similarity to pretraining data --> using all sites predictions

'''


import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, gaussian_kde
from scipy.special import log_softmax


AMINOACIDS = list('ACDEFGHIKLMNPQRSTVWY')


def form_maps():
    ## pdbid -> sequence
    df = pd.read_csv('T2837_ddg_experimental.csv')
    pdbid_to_sequence = {}
    for _, row in df.iterrows():
        pdbid = row['pdbid']
        sequence = row['sequence']
        pdbid_to_sequence[pdbid] = sequence
    sequence_to_pdbid = {v: k for k, v in pdbid_to_sequence.items()}
    
    ## seq_id -> sequence
    seq_id_to_sequence = {}
    with open('t2837.fasta', 'r') as f:
        lines = f.readlines()
        for i in range(0, len(lines), 2):
            seq_id = lines[i].strip()[1:]  # remove '>'
            sequence = lines[i+1].strip()
            seq_id_to_sequence[seq_id] = sequence
    sequence_to_seq_id = {v: k for k, v in seq_id_to_sequence.items()}
    
    ## seq_id -> pdbid
    seq_id_to_pdbid = {}
    for seq_id, sequence in seq_id_to_sequence.items():
        if sequence in sequence_to_pdbid:
            pdbid = sequence_to_pdbid[sequence]
            seq_id_to_pdbid[seq_id] = pdbid
    pdbid_to_seq_id = {v: k for k, v in seq_id_to_pdbid.items()}

    return (pdbid_to_sequence, sequence_to_pdbid), \
            (seq_id_to_sequence, sequence_to_seq_id), \
            (seq_id_to_pdbid, pdbid_to_seq_id)


def read_blast_results_seq_id_to_max_similarity():

    columns = 'qseqid sseqid pident length qlen slen evalue bitscore'
    df = pd.read_csv('t2837_on_casp12.tsv', sep='\t', names=columns.split())

    # consider just the similarity of the highest bitscore: lower bitscores may have higher similarity but just have partial alignments and thus may have very different structures
    # group by qseqid and keep the row with the highest bitscore
    df_closest = df.loc[df.groupby('qseqid')['bitscore'].idxmax()]

    seq_id_to_max_similarity = dict(zip(df_closest['qseqid'], df_closest['pident']))

    return seq_id_to_max_similarity


def wt_rank_and_logproba_distribution_by_similarity(seq_id_to_max_similarity, pdbid_to_seq_id, model_version):

    results_all_sites_df = pd.read_csv(f'./results_all_sites/csv_files/{model_version}.csv')

    for i, row in tqdm(results_all_sites_df.iterrows(), total=len(results_all_sites_df)):
        pdbid = row['pdb']
        wt_aa = row['resname']
        logits = [row[f'logit_{aa}'] for aa in AMINOACIDS]
        wt_aa_index = AMINOACIDS.index(wt_aa)
        wt_logit = logits[wt_aa_index]
        rank = sum([1 for logit in logits if logit > wt_logit])
        results_all_sites_df.at[i, 'wt_rank'] = rank
        logprobas = log_softmax(np.array(logits))
        wt_logproba = logprobas[wt_aa_index]
        results_all_sites_df.at[i, 'wt_logproba'] = wt_logproba
        seq_id = pdbid_to_seq_id.get(pdbid, None)
        similarity = seq_id_to_max_similarity.get(seq_id, np.nan)
        results_all_sites_df.at[i, 'similarity_to_pretraining'] = similarity
    
    # save the dataframe with the added columns
    results_all_sites_df.to_csv(f'./results_all_sites/csv_files/{model_version}.csv', index=False)

    make_density_scatterplot(results_all_sites_df, x_axis='wt_rank')
    make_density_scatterplot(results_all_sites_df, x_axis='wt_logproba')
    make_boxplot_of_rank_at_similarity_cutoff(results_all_sites_df)


def make_density_scatterplot(results_all_sites_df, x_axis):

    # now plot the distribution of wt_rank stratified by similarity
    # make it a scatterplot colored by density of nearby points
    plt.figure(figsize=(7, 5))
    x = results_all_sites_df[x_axis].values
    y = results_all_sites_df['similarity_to_pretraining'].values
    # remove nan values
    mask = ~np.isnan(x) & ~np.isnan(y)
    x = x[mask]
    y = y[mask]
    # scatterplot colored by density

    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)

    # Sort the points by density so that densest points are on top
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    plt.scatter(x, y, c=z, cmap='cividis')

    # compute spearman correlation
    spearman_corr, spearman_pval = spearmanr(x, y)

    if x_axis == 'wt_rank':
        plt.xlabel('Wild-Type Amino Acid Rank', fontsize=16)
    elif x_axis == 'wt_logproba':
        plt.xlabel('Wild-Type Amino Acid Log-Probability', fontsize=16)

    plt.ylabel('Similarity to Pretraining Data (%)', fontsize=16)
    plt.title(MODEL_TO_PRETTY_NAME[model_version] + '\n' + rf'$\rho$={spearman_corr:.2f} (p={spearman_pval:.2e})', fontsize=18)
    plt.tight_layout()
    plt.savefig(f'./results_all_sites/plots/{model_version}_{x_axis}_vs_similarity.png')
    plt.close()

def make_boxplot_of_rank_at_similarity_cutoff(results_all_sites_df):

    similarity_cutoff = 50  # percent
    low_similarity_ranks = results_all_sites_df[results_all_sites_df['similarity_to_pretraining'] < similarity_cutoff]['wt_rank'].values
    high_similarity_ranks = results_all_sites_df[results_all_sites_df['similarity_to_pretraining'] >= similarity_cutoff]['wt_rank'].values
    plt.figure(figsize=(6, 6))
    data = [low_similarity_ranks, high_similarity_ranks]
    plt.boxplot(data, labels=[f'< {similarity_cutoff}%', f'≥ {similarity_cutoff}%'])
    plt.ylabel('Wild-Type Amino Acid Rank', fontsize=16)
    plt.title(MODEL_TO_PRETTY_NAME[model_version] + '\n' + f'Rank Distribution at Similarity Cutoff of {similarity_cutoff}%', fontsize=18)
    plt.tight_layout()
    plt.savefig(f'./results_all_sites/plots/{model_version}_rank_boxplot_at_{similarity_cutoff}pct_similarity.png')
    plt.close()


MODEL_TO_PRETTY_NAME = {
    'stability_oracle': 'Stability-Oracle (+ cDNA117k)',

    'proteinmpnn_v_48_002': 'ProteinMPNN 0.02',
    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_000': r'HERMES-$\mathit{fixed}$ 0.00',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.00',
    'hermes_py_000__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.00',
    'hermes_py_000_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.00 + cDNA117k',
    'hermes_py_000_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.00 + cDNA117k',

    'hermes_py_050': r'HERMES-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': r'HERMES-$\mathit{amortized}$ 0.50',
    'hermes_py_050__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': r'HERMES-$\mathit{fixed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_cdna117k_ddg_st__relaxed_nrep1_ens1_nowt_side12_bb0': r'HERMES-$\mathit{relaxed}$ 0.50 + cDNA117k',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st': r'HERMES-$\mathit{amortized}$ 0.50 + cDNA117k',
}


if __name__ == '__main__':

    (pdbid_to_sequence, sequence_to_pdbid), \
    (seq_id_to_sequence, sequence_to_seq_id), \
    (seq_id_to_pdbid, pdbid_to_seq_id) = form_maps()

    seq_id_to_max_similarity = read_blast_results_seq_id_to_max_similarity()

    for model_version in ['hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_cdna117k_ddg_st']:
        wt_rank_and_logproba_distribution_by_similarity(seq_id_to_max_similarity, pdbid_to_seq_id, model_version)


