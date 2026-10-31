
'''
Same as suggest_high_scoring_mutations_with_proteinmpnn.py, but without any cap on the
number of suggested mutations and without any filtering of sites: every candidate
mutation at every site is kept and reported, ranked, along with the data needed to
apply the filters downstream.

This is the ProteinMPNN counterpart of suggest_high_scoring_mutations_all.py:
  - there is no `num_mutations = 80` global cap, and no `maximum_muts_same_site`
    per-site cap;
  - the prefusion set is not restricted to core residues (`sasa <= 1`); `sasa` is
    reported as a column instead;
  - the pre/post set is not restricted to mutations that are stabilizing in pre and
    destabilizing in post; `delta_logit_pre` and `delta_logit_post` are reported as
    columns instead.

Cysteines are still excluded (both as wild type and as mutant), as in the original.

Outputs, for each antigen:
    {antigen}/suggested_mutations__{antigen}__{model}__stabilize_prefusion__all_mutations.csv
    {antigen}/suggested_mutations__{antigen}__{model}__stab_pre_destab_post__all_mutations.csv
'''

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


def load_sym_unit_results(antigen, model, pre_or_post):
    '''ProteinMPNN predictions for one symmetric unit, with wt_aa/resnum/mt_aa parsed and cysteines dropped.'''

    df_results = pd.read_csv(f'../{antigen}/results_all_sites/{model}.csv')

    # isolate pdb and symmetric unit
    pdb, chain_strs = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
    df_results = df_results.loc[(df_results['pdb'] == pdb) & (df_results['chain'].isin(chain_strs))].copy()

    # parse wt_aa and resnum from mutation string for merging and filtering
    df_results[['wt_aa', 'resnum', 'mt_aa']] = df_results['mutation'].apply(
        lambda m: pd.Series(parse_mutation(m), index=['wt_aa', 'resnum', 'mt_aa'])
    )

    # exclude cysteines
    df_results = df_results.loc[(df_results['wt_aa'] != 'C') & (df_results['mt_aa'] != 'C')]

    return df_results


def stabilize_prefusion(antigen, model, pre_or_post='pre'):
    '''All mutations at all sites of the {pre,post}fusion structure, ranked by delta_logit.

    Sites are not filtered by burial; `sasa` is reported so that the core filter
    (`sasa <= 1`) can be applied downstream.
    '''

    df_results = load_sym_unit_results(antigen, model, pre_or_post)

    # merge with structural info to get sasa; deduplicate to one row per (pdb, resnum, resname)
    df_info = pd.read_csv(f'../{antigen}/structural_info.csv')
    df_info_dedup = (
        df_info.drop_duplicates(subset=['pdb', 'resnum', 'resname'])
        [['pdb', 'resnum', 'resname', 'sasa']]
        .rename(columns={'resname': 'wt_aa'})
    )
    df_results = pd.merge(df_results, df_info_dedup, on=['pdb', 'resnum', 'wt_aa'], how='inner')

    print(f'number of mutations in {pre_or_post}: {len(df_results)}')

    df_results = df_results.rename(columns={'log_p_mt__minus__log_p_wt': 'delta_logit'})

    # most positive mutations first for pre, most negative first for post; no truncation, no per-site cap
    df_good = df_results.sort_values('delta_logit', ascending=(pre_or_post == 'post'))

    type = 'stabilize_prefusion' if pre_or_post == 'pre' else 'destabilize_postfusion'

    df_good = df_good[['pdb', 'chain', 'mutation', 'delta_logit', 'sasa']].copy()
    df_good['type'] = type

    outpath = f'{antigen}/suggested_mutations__{antigen}__{model}__{type}__all_mutations.csv'
    df_good.to_csv(outpath, index=False)
    print(f'wrote {len(df_good)} mutations to {outpath}')
    print(f"num_unique_resnums: {len(np.unique(list(map(lambda x: x[1:-1], df_good['mutation'].values))))}")


def stab_pre_destab_post(antigen, model):
    '''All mutations present in both structures, ranked by pre/post divergence.

    Mutations are not filtered on being stabilizing in pre and destabilizing in post;
    `delta_logit_pre` and `delta_logit_post` are reported so that the filter
    (`delta_logit_pre > 0` and `delta_logit_post < 0`) can be applied downstream.
    '''

    df_list = []
    for pre_or_post in ['pre', 'post']:
        df_loc = load_sym_unit_results(antigen, model, pre_or_post)
        df_loc = df_loc.rename(columns={'log_p_mt__minus__log_p_wt': f'delta_logit_{pre_or_post}'})
        df_list.append(df_loc[['mutation', f'delta_logit_{pre_or_post}']])

    df = pd.merge(*df_list, on=['mutation'])

    # mutations with the most divergence first; no filtering, no truncation, no per-site cap
    df['delta_logit_pre__minus__delta_logit_post'] = df['delta_logit_pre'] - df['delta_logit_post']
    df_good = df.sort_values('delta_logit_pre__minus__delta_logit_post', ascending=False)

    outpath = f'{antigen}/suggested_mutations__{antigen}__{model}__stab_pre_destab_post__all_mutations.csv'
    df_good.to_csv(outpath, index=False)
    print(f'wrote {len(df_good)} mutations to {outpath}')
    print(f"num_unique_resnums: {len(np.unique(list(map(lambda x: x[1:-1], df_good['mutation'].values))))}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('antigens', type=str, nargs='+', choices=list(ANTIGEN_TO_SYM_UNIT.keys()))
    parser.add_argument('--model', type=str, default='proteinmpnn_v_48_030')
    args = parser.parse_args()

    for antigen in args.antigens:
        print(f'=== {antigen} ===')
        os.makedirs(antigen, exist_ok=True)
        stabilize_prefusion(antigen, args.model, pre_or_post='pre')
        stab_pre_destab_post(antigen, args.model)
