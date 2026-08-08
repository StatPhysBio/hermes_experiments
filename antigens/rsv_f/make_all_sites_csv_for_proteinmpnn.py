
import os
import numpy as np
import pandas as pd

AMINOACIDS = ["A","C","D","E","F","G","H","I","K","L","M","N","P","Q","R","S","T","V","W","Y"]

pre_or_post_to_pdb_and_chains = {
    'pre': ('4jhw_trimer', ['A'], ['A-B-C']),
    'post': ('3rrr', ['A', 'B'], ['A-C-E', 'B-D-F']),
}


def expand_row(row):

    pdb = row['pdb']
    chain = row['chain']
    wt_aa = row['resname']
    resnum = int(row['resnum'])

    new_rows = []
    for mt_aa in AMINOACIDS:

        if mt_aa == wt_aa:
            continue

        mutation = f'{wt_aa}{resnum}{mt_aa}'

        newrow = {
            'pdb': pdb,
            'chain': chain,
            'mutation': mutation
        }
        new_rows.append(newrow)
    
    return new_rows



if __name__ == '__main__':

    df_info = pd.read_csv('structural_info.csv')

    ## filter only asymmetric units

    df_filtered = []
    for pre_or_post in ['pre', 'post']:

        pdb, chain_list, chain_mpnn_list = pre_or_post_to_pdb_and_chains[pre_or_post]
        df_ = df_info.loc[np.logical_and(df_info['pdb'] == pdb, df_info['chain'].isin(chain_list))].copy()

        # add weight-tying by mapping to multiple-chains
        base_chain_to_multi_chain = dict(zip(chain_list, chain_mpnn_list))
        df_['chain'] = df_['chain'].map(base_chain_to_multi_chain)
        
        df_filtered.append(df_)
    
    df_filtered = pd.concat(df_filtered)


    ## make all possible mutations

    out_rows = []
    for idx, row in df_filtered.iterrows():
        try:
            expanded = expand_row(row)
            out_rows.extend(expanded)
        except Exception as e:
            print(f"Row {idx} skipped: {e}")

    final_df = pd.DataFrame(out_rows)

    final_df.to_csv('all_sites_single_chain_for_proteinmpnn.csv', index=False)


