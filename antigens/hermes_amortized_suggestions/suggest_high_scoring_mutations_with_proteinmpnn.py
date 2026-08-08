
import os
import re
import numpy as np
import pandas as pd
import argparse

AMINOACIDS_NO_C = 'GPAVILMFYWSTNQRHKDE'

# chain is the hyphen-joined symmetric unit string used in proteinmpnn output
ANTIGEN_TO_SYM_UNIT = {
    'rsv_f': {
        'pre': ('4jhw_trimer', ['A-B-C']),
        'post': ('3rrr', ['A-C-E', 'B-D-F']),
    },
    'denv_e': {
        'pre': ('1OAN', ['A-B']),
        'post': ('1ok8', ['A-B-C']),
    },
}

BASE_INFO_COLUMNS = ['pdb', 'chain', 'resname', 'resnum', 'insertion_code']


def parse_mutation(mutation):
    m = re.match(r'^([A-Z])(\d+)([A-Z])$', mutation)
    return m.group(1), int(m.group(2)), m.group(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('antigen', type=str)
    args = parser.parse_args()

    antigen = args.antigen
    os.makedirs(antigen, exist_ok=True)

    num_mutations = 80
    model = 'proteinmpnn_v_48_030'

    for maximum_muts_same_site in [3]:

        ## first, only pre
        for pre_or_post in ['pre']:

            # load results and structural info (sec_struc and sasa)
            df_results = pd.read_csv(f'../{antigen}/results_all_sites/{model}.csv')
            df_info = pd.read_csv(f'../{antigen}/structural_info.csv')

            # isolate pdb and symmetric unit
            pdb, chain_strs = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
            df_results = df_results.loc[(df_results['pdb'] == pdb) & (df_results['chain'].isin(chain_strs))].copy()

            # parse wt_aa and resnum from mutation string for merging and filtering
            parsed = df_results['mutation'].apply(lambda m: pd.Series(parse_mutation(m), index=['wt_aa', 'resnum', 'mt_aa']))
            df_results[['wt_aa', 'resnum', 'mt_aa']] = parsed

            # merge with structural info to get sasa; deduplicate to one row per (pdb, resnum, resname)
            df_info_dedup = (
                df_info.drop_duplicates(subset=['pdb', 'resnum', 'resname'])
                [['pdb', 'resnum', 'resname', 'sasa']]
                .rename(columns={'resname': 'wt_aa'})
            )
            df_results = pd.merge(df_results, df_info_dedup, on=['pdb', 'resnum', 'wt_aa'], how='inner')

            # consider core residues only
            df_results = df_results.loc[df_results['sasa'] <= 1]

            # exclude cysteines
            df_results = df_results.loc[(df_results['wt_aa'] != 'C') & (df_results['mt_aa'] != 'C')]

            print(f'number of core mutations in {pre_or_post}: {len(df_results)}')

            df_results = df_results.rename(columns={'log_p_mt__minus__log_p_wt': 'delta_logit'})

            # only consider at most k mutations per site (keep top k by delta_logit)
            df_results = df_results.sort_values('delta_logit', ascending=False)
            df_results = df_results.groupby('resnum').head(maximum_muts_same_site)

            # display most positive mutations
            df_sorted = df_results.sort_values('delta_logit', ascending=(pre_or_post == 'post'))
            df_good = df_sorted.iloc[:num_mutations]

            type = 'stabilize_prefusion' if pre_or_post == 'pre' else 'destabilize_postfusion'

            df_good = df_good[['pdb', 'chain', 'mutation', 'delta_logit']]
            df_good['type'] = type
            df_good.to_csv(f'{antigen}/suggested_mutations__{antigen}__{model}__{type}__max_per_site_{maximum_muts_same_site}.csv', index=False)
            print(f"num_unique_resnums: {len(np.unique(list(map(lambda x: x[1:-1], df_good['mutation'].values))))}")


        ## second, good for prefusion, bad for postfusion

        df_results_all = pd.read_csv(f'../{antigen}/results_all_sites/{model}.csv')

        df_list = []
        for pre_or_post in ['pre', 'post']:
            pdb, chain_strs = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
            df_loc = df_results_all.loc[
                (df_results_all['pdb'] == pdb) & (df_results_all['chain'].isin(chain_strs))
            ].copy()

            df_loc[['wt_aa', 'resnum', 'mt_aa']] = df_loc['mutation'].apply(
                lambda m: pd.Series(parse_mutation(m), index=['wt_aa', 'resnum', 'mt_aa'])
            )
            df_loc = df_loc.loc[(df_loc['wt_aa'] != 'C') & (df_loc['mt_aa'] != 'C')]

            df_loc = df_loc.rename(columns={'log_p_mt__minus__log_p_wt': f'delta_logit_{pre_or_post}'})
            df_list.append(df_loc[['mutation', f'delta_logit_{pre_or_post}']])

        df = pd.merge(*df_list, on=['mutation'])

        # only consider mutations that are more beneficial than wt in prefusion, and less beneficial than wt in postfusion
        df['delta_logit_pre__positive'] = df['delta_logit_pre'] > 0
        df['delta_logit_post__negative'] = df['delta_logit_post'] < 0
        df = df.loc[df['delta_logit_pre__positive'] & df['delta_logit_post__negative']]

        # display mutations with the most divergence, only allow max per site
        df['delta_logit_pre__minus__delta_logit_post'] = df['delta_logit_pre'] - df['delta_logit_post']

        df = df.sort_values('delta_logit_pre__minus__delta_logit_post', ascending=False)

        curr_num_muts = 0
        resnums_counts = {}
        rows_good = []
        for _, row in df.iterrows():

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

        df_good.to_csv(f'{antigen}/suggested_mutations__{antigen}__{model}__stab_pre_destab_post__max_per_site_{maximum_muts_same_site}.csv', index=False)
        print(f"num_unique_resnums: {len(np.unique(list(map(lambda x: x[1:-1], df_good['mutation'].values))))}")
