



import numpy as np
import pandas as pd



ANTIGEN_TO_PDBS_ASYM_UNITS = {
    'rsv_f': (('4jhw_trimer', 'A'), ('3rrr', 'A-B')),
    'hmpv_f': (('5WB0_trimer', 'A'), ('5l1x', 'A-B')),
    'denv_e': (('1OAN', 'A'), ('1ok8', 'A')),
    'sars_cov_2': (('6VSB', 'A'), ('8FDW', 'A')),
}

def print_alignment(seq1, seq2):
    assert len(seq1) == len(seq2)

    alignment_str = ''
    for aa1, aa2 in zip(seq1, seq2):
        if aa1 == aa2:
            alignment_str += '|'
        else:
            alignment_str += ' '

    max_chars = 150

    num_chunks = len(seq1) // max_chars
    if len(seq1) % max_chars != 0:
        num_chunks += 1
    
    for n in range(num_chunks):
        print(seq1[n*max_chars : (n+1)*max_chars])
        print(alignment_str[n*max_chars : (n+1)*max_chars])
        print(seq2[n*max_chars : (n+1)*max_chars])
        print()


if __name__ == '__main__':

    antigen = 'denv_e'

    for antigen in ['denv_e', 'rsv_f', 'hmpv_f', 'sars_cov_2']:

        df = pd.read_csv(f'./{antigen}/structural_info.csv')

        (pdb_pre, chain_pre), (pdb_post, chain_post) = ANTIGEN_TO_PDBS_ASYM_UNITS[antigen]
        chains_pre = chain_pre.split('-')
        chains_post = chain_post.split('-')

        df_pre = df.loc[df['pdb'] == pdb_pre]
        df_pre = df_pre.loc[df_pre['chain'].isin(chains_pre)]
        df_pre = df_pre[['resnum', 'resname']]

        df_post = df.loc[df['pdb'] == pdb_post]
        df_post = df_post.loc[df_post['chain'].isin(chains_post)]
        df_post = df_post[['resnum', 'resname']]

        df_pre = df_pre.rename(columns={'resname': 'resname_pre'})
        df_post = df_post.rename(columns={'resname': 'resname_post'})

        df_inner = pd.merge(df_pre, df_post, how='inner', on='resnum')

        df_inner = df_inner.sort_values('resnum')

        seq_pre = ''.join(df_inner['resname_pre'].values)
        seq_post = ''.join(df_inner['resname_post'].values)

        print('-'*75 + ' ' + antigen + ' ' + '-'*75)
        print()
        print_alignment(seq_pre, seq_post)

