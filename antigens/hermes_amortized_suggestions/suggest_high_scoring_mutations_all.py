
'''
Same as suggest_high_scoring_mutations.py, but without any cap on the number of
suggested mutations and without any filtering of sites: every candidate mutation at
every site is kept and reported, ranked, along with the data needed to apply the
filters downstream.

Specifically:
  - there is no `num_mutations = 80` global cap, and no `maximum_muts_same_site`
    per-site cap (with `max_per_site_19` the per-site cap was already vacuous, since
    there are at most 18 mutations per site in AMINOACIDS_NO_C);
  - the prefusion set is not restricted to core residues (`sasa <= 1`); `sasa` is
    reported as a column instead;
  - the pre/post set is not restricted to mutations that are stabilizing in pre and
    destabilizing in post; `delta_logit_pre` and `delta_logit_post` are reported as
    columns instead.

Outputs, for each antigen:
    {antigen}/suggested_mutations__{antigen}__{model}__stabilize_prefusion__all_mutations.csv
    {antigen}/suggested_mutations__{antigen}__{model}__stab_pre_destab_post__all_mutations.csv
'''

import os
import numpy as np
import pandas as pd
import argparse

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
    'rvfv': {
        'pre': ('9v6r', ['B']),
        'post': ('6egu', ['B']),
    }
}

BASE_INFO_COLUMNS = ['pdb', 'chain', 'resname', 'resnum', 'insertion_code']
EXTRA_INFO_COLUMNS = ['sec_struc', 'sasa']
ALL_INFO_COLUMNS = BASE_INFO_COLUMNS + EXTRA_INFO_COLUMNS


def load_base_df(antigen, model):
    # load results and structural info (sec_struc and sasa)
    df_results = pd.read_csv(f'../{antigen}/results_all_sites/{model}.csv')
    df_info = pd.read_csv(f'../{antigen}/structural_info.csv')
    return pd.merge(df_results, df_info, how='inner', on=BASE_INFO_COLUMNS)


def isolate_sym_unit(df, antigen, pre_or_post):
    pdb, chains = ANTIGEN_TO_SYM_UNIT[antigen][pre_or_post]
    df = df.loc[df['pdb'] == pdb]
    df = df.loc[df['chain'].isin(chains)]
    return df


def stabilize_prefusion(antigen, model, pre_or_post='pre'):
    '''All mutations at all sites of the {pre,post}fusion structure, ranked by delta_logit.

    Sites are not filtered by burial; `sasa` is reported so that the core filter
    (`sasa <= 1`) can be applied downstream.
    '''

    df_base = load_base_df(antigen, model)
    df_base = isolate_sym_unit(df_base, antigen, pre_or_post)

    print(f'number of residues in {pre_or_post}: {len(df_base)}')

    # construct all mutations df
    df = []
    for _, row in df_base.iterrows():

        resnum = row['resnum']
        wt_aa = row['resname']

        if wt_aa == 'C':
            continue

        wt_logit = row[f'logit_{wt_aa}']

        for mt_aa in AMINOACIDS_NO_C:
            if mt_aa == wt_aa: continue
            newrow = row[ALL_INFO_COLUMNS]
            mt_logit = row[f'logit_{mt_aa}']
            newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
            newrow['delta_logit'] = mt_logit - wt_logit
            df.append(newrow)

    df = pd.DataFrame(df)

    # most positive mutations first for pre, most negative first for post; no truncation
    df_good = df.sort_values('delta_logit', ascending=(pre_or_post == 'post'))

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

    df_base = load_base_df(antigen, model)

    # isolate pdb and symmetric units
    df_list = []
    for pre_or_post in ['pre', 'post']:
        df_loc = isolate_sym_unit(df_base.copy(), antigen, pre_or_post)

        # construct all mutations df
        df = []
        for _, row in df_loc.iterrows():

            resnum = row['resnum']
            wt_aa = row['resname']
            if wt_aa == 'C':
                continue
            wt_logit = row[f'logit_{wt_aa}']

            for mt_aa in AMINOACIDS_NO_C:
                if mt_aa == wt_aa: continue
                newrow = row[EXTRA_INFO_COLUMNS]
                newrow = newrow.rename({col: col + '_' + pre_or_post for col in EXTRA_INFO_COLUMNS})
                mt_logit = row[f'logit_{mt_aa}']
                newrow['mutation'] = f'{wt_aa}{resnum}{mt_aa}'
                newrow[f'delta_logit_{pre_or_post}'] = mt_logit - wt_logit
                df.append(newrow)

        df_list.append(pd.DataFrame(df))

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
    parser.add_argument('--model', type=str, default='hermes_py_050_ft_casp12_perc0p5_relaxed_pred')
    args = parser.parse_args()

    for antigen in args.antigens:
        print(f'=== {antigen} ===')
        os.makedirs(antigen, exist_ok=True)
        stabilize_prefusion(antigen, args.model, pre_or_post='pre')
        stab_pre_destab_post(antigen, args.model)
