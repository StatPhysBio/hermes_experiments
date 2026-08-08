
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

ANTIGEN_TO_SYM_UNIT = {
    'rsv_f': {
        'pre': ('4jhw_trimer', ['A']),
        'post': ('3rrr', ['A', 'B']),
    }
}

BASE_INFO_COLUMNS = ['pdb', 'chain', 'resname', 'resnum', 'insertion_code']
EXTRA_INFO_COLUMNS = ['sec_struc', 'sasa']
ALL_INFO_COLUMNS = BASE_INFO_COLUMNS + EXTRA_INFO_COLUMNS


if __name__ == '__main__':

    num_mutations = 50
    antigen = 'rsv_f'
    model = 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'
    maximum_muts_same_site = 2

    ## first, only pre and only post
    for pre_or_post in ['pre', 'post']:

        # load results and structural info (sec_struc and sasa
        df_results = pd.read_csv(f'./{antigen}/results_all_sites/{model}.csv')
        df_info = pd.read_csv(f'./{antigen}/structural_info.csv')
        df_base = pd.merge(df_results, df_info, how='inner', on=BASE_INFO_COLUMNS)

        # isolate pdb and symmetric units
        pdb, chains = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
        df_base = df_base.loc[df_base['pdb'] == pdb]
        df_base = df_base.loc[df_base['chain'].isin(chains)]

        # consider core residues only
        df_base = df_base.loc[df_base['sasa'] <= 1]

        # construct all mutations df
        df = []
        for i, row in df_base.iterrows():

            resnum = row['resnum']
            wt_aa = row['resname']
            wt_logit = row[f'logit_{wt_aa}']

            temp_rows = []
            temp_rows_random = []
            for mt_aa in AMINOACIDS:
                newrow = row[ALL_INFO_COLUMNS]
                mt_logit = row[f'logit_{mt_aa}']
                delta_logit = mt_logit - wt_logit
                newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
                newrow['delta_logit'] = delta_logit
                temp_rows.append(newrow)

            # only consider at most k mutations per site
            rows_to_add = sorted(temp_rows, key=lambda row: row['delta_logit'])[-maximum_muts_same_site:]
            
            df.extend(rows_to_add)
        
        df = pd.DataFrame(df)


        # display most positive mutations
        df = df.sort_values('delta_logit', ascending = (pre_or_post == 'post'))
        df_good = df.iloc[:num_mutations]

        type = 'stabilize_prefusion' if pre_or_post == 'pre' else 'destabilize_postfusion'

        df_good = df_good[['pdb', 'chain', 'mutation', 'delta_logit']]
        df_good['type'] = type
        df_good.to_csv(f'suggested_mutations__{antigen}__{model}__{type}.csv', index=False)


    ## second, random in the core of each

    for pre_or_post in ['pre', 'post']:

        # load results and structural info (sec_struc and sasa
        df_results = pd.read_csv(f'./{antigen}/results_all_sites/{model}.csv')
        df_info = pd.read_csv(f'./{antigen}/structural_info.csv')
        df_base = pd.merge(df_results, df_info, how='inner', on=BASE_INFO_COLUMNS)

        # isolate pdb and symmetric units
        pdb, chains = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
        df_base = df_base.loc[df_base['pdb'] == pdb]
        df_base = df_base.loc[df_base['chain'].isin(chains)]

        # consider core residues only
        df_base = df_base.loc[df_base['sasa'] <= 1]

        # construct all mutations df
        df = []
        for i, row in df_base.iterrows():

            resnum = row['resnum']
            wt_aa = row['resname']
            wt_logit = row[f'logit_{wt_aa}']

            temp_rows = []
            for mt_aa in AMINOACIDS:
                newrow = row[ALL_INFO_COLUMNS]
                newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
                newrow['random_score'] = np.random.uniform()
                temp_rows.append(newrow)

            # only consider at most k mutations per site
            rows_to_add = sorted(temp_rows, key=lambda row: row['random_score'])[-maximum_muts_same_site:]
            
            df.extend(rows_to_add)
        
        df = pd.DataFrame(df)


        # display most positive mutations

        df = df.sort_values('random_score', ascending = (pre_or_post == 'post'))
        df_good = df.iloc[:num_mutations]

        type = 'random_prefusion_core' if pre_or_post == 'pre' else 'random_postfusion_core'

        df_good = df_good[['pdb', 'chain', 'mutation']]
        df_good['type'] = type
        df_good.to_csv(f'suggested_mutations__{antigen}__{model}__{type}.csv', index=False)



    ## third, good for prefusion, bad for postfusion

    # load results and structural info (sec_struc and sasa
    df_results = pd.read_csv(f'./{antigen}/results_all_sites/{model}.csv')
    df_info = pd.read_csv(f'./{antigen}/structural_info.csv')
    df_base = pd.merge(df_results, df_info, how='inner', on=BASE_INFO_COLUMNS)

    # isolate pdb and symmetric units
    df_list = []
    for pre_or_post in ['pre', 'post']:
        pdb, chains = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
        df_loc = df_base.copy()
        df_loc = df_loc.loc[df_loc['pdb'] == pdb]
        df_loc = df_loc.loc[df_loc['chain'].isin(chains)]

        # construct all mutations df
        df = []
        for i, row in df_loc.iterrows():

            resnum = row['resnum']
            wt_aa = row['resname']
            wt_logit = row[f'logit_{wt_aa}']

            rows = []
            for mt_aa in AMINOACIDS:
                newrow = row[EXTRA_INFO_COLUMNS]
                newrow = newrow.rename({col: col + '_' + pre_or_post for col in EXTRA_INFO_COLUMNS})
                mt_logit = row[f'logit_{mt_aa}']
                delta_logit = mt_logit - wt_logit
                newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
                newrow[f'delta_logit_{pre_or_post}'] = delta_logit
                rows.append(newrow)
            
            df.extend(rows)

        df_list.append(pd.DataFrame(df))
    
    df = pd.merge(*df_list, on=['mutation'])

    print(df)

    # only consider mutations that are more beneficial than wt in prefusiuon, and less beneficial than wt in postfusion
    df['delta_logit_pre__positive'] = df['delta_logit_pre'] > 0
    df['delta_logit_post__negative'] = df['delta_logit_post'] < 0
    df = df.loc[df['delta_logit_pre__positive'] & df['delta_logit_post__negative']]

    # display mutations with the most divergence, only allow max
    df['delta_logit_pre__minus__delta_logit_post'] = df['delta_logit_pre'] - df['delta_logit_post']

    df = df.sort_values('delta_logit_pre__minus__delta_logit_post', ascending=False)

    curr_num_muts = 0
    resnums_counts = {}
    rows_good = []
    for _, row in df.iterrows(): # this will go in ascending order

        if curr_num_muts == num_mutations:
            break
        
        resnum = int(row['mutation'][1:-1])

        curr_count = resnums_counts.get(resnum, 0)
        curr_count += 1
        resnums_counts[resnum] = curr_count

        if curr_count <= maximum_muts_same_site:
            rows_good.append(row)
            curr_num_muts += 1
        
    df_good = pd.DataFrame(rows_good)

    df_good.to_csv(f'suggested_mutations__{antigen}__{model}__stab_pre_destab_post.csv', index=False)


    ## analysis of mutations overlap

    df_pre = pd.read_csv(f'suggested_mutations__{antigen}__{model}__stabilize_prefusion.csv')
    df_post = pd.read_csv(f'suggested_mutations__{antigen}__{model}__destabilize_postfusion.csv')
    df_pre_and_post = pd.read_csv(f'suggested_mutations__{antigen}__{model}__stab_pre_destab_post.csv')
    
    print(f"{2*num_mutations - len(set(list(df_pre['mutation'].values)).union(set(list(df_post['mutation'].values))))} / {num_mutations}  overlap mutations pre vs post")
    print(f"{2*num_mutations - len(set(list(df_pre['mutation'].values)).union(set(list(df_pre_and_post['mutation'].values))))} / {num_mutations}  overlap mutations pre vs pre_and_post")
    print(f"{2*num_mutations - len(set(list(df_post['mutation'].values)).union(set(list(df_pre_and_post['mutation'].values))))} / {num_mutations}  overlap mutations post vs pre_and_post")
