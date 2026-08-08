

import os
import numpy as np
import pandas as pd

AMINOACIDS_NO_C = 'GPAVILMFYWSTNQRHKDE'

ANTIGEN_TO_SYM_UNIT = {
    'rsv_f': {
        'pre': ('4jhw_trimer', ['A']),
        'post': ('3rrr', ['A', 'B']),
    },
    'denv_e': {
        'pre': ('1OAN', ['A']),
        'post': ('1ok8', ['A']),
    },
}

BLOSUM62 = {
    'C': {'C': 9, 'S': -1, 'T': -1, 'A': 0, 'G': -3, 'P': -3, 'D': -3, 'E': -4, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': -2, 'Y': -2, 'F': -2},
    'S': {'C': -1, 'S': 4, 'T': 1, 'A': 1, 'G': 0, 'P': -1, 'D': 0, 'E': 0, 'Q': 0, 'N': 1, 'H': -1, 'R': -1, 'K': 0, 'M': -1, 'I': -2, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -2},
    'T': {'C': -1, 'S': 1, 'T': 5, 'A': 0, 'G': -2, 'P': -1, 'D': -1, 'E': -1, 'Q': -1, 'N': 0, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -2, 'Y': -2, 'F': -2},
    'A': {'C': 0, 'S': 1, 'T': 0, 'A': 4, 'G': 0, 'P': -1, 'D': -2, 'E': -1, 'Q': -1, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -3, 'Y': -2, 'F': -2},
    'G': {'C': -3, 'S': 0, 'T': -2, 'A': 0, 'G': 6, 'P': -2, 'D': -1, 'E': -2, 'Q': -2, 'N': 0, 'H': -2, 'R': -2, 'K': -2, 'M': -3, 'I': -4, 'L': -4, 'V': -3, 'W': -2, 'Y': -3, 'F': -3},
    'P': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': 7, 'D': -1, 'E': -1, 'Q': -1, 'N': -1, 'H': -2, 'R': -2, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -4, 'Y': -3, 'F': -4},
    'D': {'C': -3, 'S': 0, 'T': -1, 'A': -2, 'G': -1, 'P': -1, 'D': 6, 'E': 2, 'Q': 0, 'N': 1, 'H': -1, 'R': -2, 'K': -1, 'M': -3, 'I': -3, 'L': -4, 'V': -3, 'W': -4, 'Y': -3, 'F': -3},
    'E': {'C': -4, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 2, 'E': 5, 'Q': 2, 'N': 0, 'H': 0, 'R': 0, 'K': 1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'Q': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 0, 'E': 2, 'Q': 5, 'N': 0, 'H': 0, 'R': 1, 'K': 1, 'M': 0, 'I': -3, 'L': -2, 'V': -2, 'W': -2, 'Y': -1, 'F': -3},
    'N': {'C': -3, 'S': 1, 'T': 0, 'A': -2, 'G': 0, 'P': -2, 'D': 1, 'E': 0, 'Q': 0, 'N': 6, 'H': 1, 'R': 0, 'K': 0, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -4, 'Y': -2, 'F': -3},
    'H': {'C': -3, 'S': -1, 'T': -2, 'A': -2, 'G': -2, 'P': -2, 'D': -1, 'E': 0, 'Q': 0, 'N': 1, 'H': 8, 'R': 0, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -2, 'Y': 2, 'F': -1},
    'R': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': -2, 'D': -2, 'E': 0, 'Q': 1, 'N': 0, 'H': 0, 'R': 5, 'K': 2, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': -3, 'Y': -2, 'F': -3},
    'K': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': -1, 'E': 1, 'Q': 1, 'N': 0, 'H': -1, 'R': 2, 'K': 5, 'M': -1, 'I': -3, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'M': {'C': -1, 'S': -1, 'T': -1, 'A': -1, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': 0, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': 5, 'I': 1, 'L': 2, 'V': 1, 'W': -1, 'Y': -1, 'F': 0},
    'I': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': 1, 'I': 4, 'L': 2, 'V': 3, 'W': -3, 'Y': -1, 'F': 0},
    'L': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -4, 'E': -3, 'Q': -2, 'N': -3, 'H': -3, 'R': -2, 'K': -2, 'M': 2, 'I': 2, 'L': 4, 'V': 1, 'W': -2, 'Y': -1, 'F': 0},
    'V': {'C': -1, 'S': -2, 'T': 0, 'A': 0, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': -2, 'N': -3, 'H': -3, 'R': -3, 'K': -2, 'M': 1, 'I': 3, 'L': 1, 'V': 4, 'W': -3, 'Y': -1, 'F': -1},
    'W': {'C': -2, 'S': -3, 'T': -2, 'A': -3, 'G': -2, 'P': -4, 'D': -4, 'E': -3, 'Q': -2, 'N': -4, 'H': -2, 'R': -3, 'K': -3, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': 11, 'Y': 2, 'F': 1},
    'Y': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -3, 'D': -3, 'E': -2, 'Q': -1, 'N': -2, 'H': 2, 'R': -2, 'K': -2, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': 2, 'Y': 7, 'F': 3},
    'F': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -4, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -1, 'R': -3, 'K': -3, 'M': 0, 'I': 0, 'L': 0, 'V': -1, 'W': 1, 'Y': 3, 'F': 6}
}


if __name__ == '__main__':

    num_sites = 80

    for antigen in ['rsv_f', 'denv_e']:

        df_struc_info = pd.read_csv(f'{antigen}/{antigen}_structural_info.csv')

        ## sample num_sites sites in core of prefusion, excluding C, sample 2 out of the top 4 blosum scores, excluding C
        pdbid, chains = ANTIGEN_TO_SYM_UNIT[antigen]['pre']
        
        df_struc_info_pre = df_struc_info.loc[np.logical_and(df_struc_info['pdb'] == pdbid, df_struc_info['chain'].isin(chains))]
        df_struc_info_pre_core = df_struc_info_pre.loc[df_struc_info_pre['sasa'] <= 1.0]
        df_struc_info_pre_core_no_c = df_struc_info_pre_core.loc[~df_struc_info_pre_core['resname'].isin(['C'])]

        # sample num_sites sites in core of prefusion, excluding C. each row is a site so it's easy
        rng = np.random.default_rng(seed=42)
        sampled_rows = df_struc_info_pre_core_no_c.sample(n=num_sites, random_state=rng)

        samples_pre_core_rows = []

        for _, row in sampled_rows.iterrows():
            resname = row['resname']
            resnum = row['resnum']
            blosum_scores = BLOSUM62[resname]
            blosum_scores_no_c = {aa: score for aa, score in blosum_scores.items() if aa not in ['C', resname]} # also exclude wt
            top_4_aa = sorted(blosum_scores_no_c, key=blosum_scores_no_c.get, reverse=True)[:4]
            sampled_aas = rng.choice(top_4_aa, size=2, replace=False)
            for aa in sampled_aas:
                mut = f'{resname}{resnum}{aa}'
                samples_pre_core_rows.append(
                    {'pdb': row['pdb'], 'chain': row['chain'], 'mutation': mut, 'blosum_score': blosum_scores[aa]}
                )
        # save
        df_samples_pre_core = pd.DataFrame(samples_pre_core_rows)
        df_samples_pre_core.to_csv(f'{antigen}/suggested_mutations__{antigen}__blosum62_prefusion_core.csv', index=False)
        

        ## sample num_sites anywhere that is both in the prefusion and in the postfusion structure. basically just merge on resnum and resname
        pdbid_pre, chains_pre = ANTIGEN_TO_SYM_UNIT[antigen]['pre']
        pdbid_post, chains_post = ANTIGEN_TO_SYM_UNIT[antigen]['post']

        df_struc_info_pre = df_struc_info.loc[np.logical_and(df_struc_info['pdb'] == pdbid_pre, df_struc_info['chain'].isin(chains_pre))]
        df_struc_info_pre_no_c = df_struc_info_pre.loc[~df_struc_info_pre['resname'].isin(['C'])]

        df_struc_info_post = df_struc_info.loc[np.logical_and(df_struc_info['pdb'] == pdbid_post, df_struc_info['chain'].isin(chains_post))]
        df_struc_info_post_no_c = df_struc_info_post.loc[~df_struc_info_post['resname'].isin(['C'])]

        df_merged = pd.merge(df_struc_info_pre_no_c, df_struc_info_post_no_c, on=['resnum', 'resname'], suffixes=('_pre', '_post'))

        sampled_rows = df_merged.sample(n=num_sites, random_state=rng)
        samples_pre_post_rows = []

        for _, row in sampled_rows.iterrows():
            resname = row['resname']
            resnum = row['resnum']
            blosum_scores = BLOSUM62[resname]
            blosum_scores_no_c = {aa: score for aa, score in blosum_scores.items() if aa not in ['C', resname]} # also exclude wt
            top_4_aa = sorted(blosum_scores_no_c, key=blosum_scores_no_c.get, reverse=True)[:4]
            sampled_aas = rng.choice(top_4_aa, size=2, replace=False)
            for aa in sampled_aas:
                mut = f'{resname}{resnum}{aa}'
                samples_pre_post_rows.append(
                    {'pdb_pre': row['pdb_pre'], 'chain_pre': row['chain_pre'], 'pdb_post': row['pdb_post'], 'chain_post': row['chain_post'], 'mutation': mut, 'blosum_score': blosum_scores[aa]}
                )
        df_samples_pre_post = pd.DataFrame(samples_pre_post_rows)
        df_samples_pre_post.to_csv(f'{antigen}/suggested_mutations__{antigen}__blosum62_pre_and_post.csv', index=False)

