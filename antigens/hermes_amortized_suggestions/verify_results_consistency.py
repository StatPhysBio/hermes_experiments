
import os
import json
import numpy as np
import pandas as pd

from results import compute_rosetta_stat



if __name__ == '__main__':

    NUM_BOOTSTRAP_SAMPLES = 200
    agg_stat = 'top20_avg'
    max_per_site = 3

    for antigen in ['rsv_f', 'denv_e']:

        selection_key_to_csvpath = {
            'prefusion_core_stab': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_{max_per_site}.csv', 'delta_logit', 'pre_pos'),
            'prefusion_core_random': (f'{antigen}/suggested_mutations__{antigen}__random_prefusion_core__max_per_site_{max_per_site}.csv', None, 'pre_pos'),
            'stab_pre_destab_post': (f'{antigen}/suggested_mutations__{antigen}__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post__max_per_site_{max_per_site}.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
            'pre_post_random': (f'{antigen}/suggested_mutations__{antigen}__random_pre_and_post__max_per_site_{max_per_site}.csv', None, 'pre_pos_post_neg'),
        }

        filename = f'{antigen}/rosetta_scores_dict__{NUM_BOOTSTRAP_SAMPLES}_samples__{max_per_site}__{agg_stat}.json'
        print(filename)
        with open(filename, 'r') as f:
            rosetta_scores_dict = json.load(f)
        
        if antigen == 'rsv_f':
            wt_mut = 'S55S'
        elif antigen == 'denv_e':
            wt_mut = 'T55T'
        else:
            raise ValueError(f'Unknown antigen {antigen}')

        antigen_to_key_to_pdbid = {
            'rsv_f': {
                'pre_pos': '4jhw',
                'post_neg': '3rrr',
            },
            'denv_e': {
                'pre_pos': '1oan',
                'post_neg': '1ok8',
            }
        }

        for key in ['pre_pos', 'post_neg']:

            pre_computed_mut_to_score = rosetta_scores_dict[key]['all']

            path = f'rosetta_analysis/prospective_analysis/{antigen_to_key_to_pdbid[antigen][key]}_raw_data_50_replicates.csv'
            print('\t', key, path, np.mean(list(pre_computed_mut_to_score.values())))
            
            df_raw = pd.read_csv(path)
            df_raw['mutation'] = df_raw['base_name'].apply(lambda x: x.split('_')[-1])

            df_stats = compute_rosetta_stat(df_raw, agg_stat)
            df_stats['rosetta_delta_reu'] = df_stats.loc[df_stats['mutation'] == wt_mut][agg_stat].values[0] - df_stats[agg_stat]

            for mut in pre_computed_mut_to_score:
                if mut not in df_stats['mutation'].values:
                    print(f'Mutation {mut} not found in raw data for {antigen} {key}')
                else:
                    pre_computed_hit = pre_computed_mut_to_score[mut]
                    computed_score = df_stats.loc[df_stats['mutation'] == mut]['rosetta_delta_reu'].values[0]

                    if key == 'pre_pos':
                        computed_hit = computed_score > 0
                    elif key == 'post_neg':
                        computed_hit = computed_score < 0

                    assert np.isclose(pre_computed_hit, computed_hit), f'Score mismatch for {mut} in {antigen} {key}: pre-computed {pre_computed_hit}, computed {computed_hit}'

        for key in ['pre_pos_post_neg']:
            
            pre_computed_mut_to_score = rosetta_scores_dict[key]['all']

            path_pre = f'rosetta_analysis/prospective_analysis/{antigen_to_key_to_pdbid[antigen]["pre_pos"]}_raw_data_50_replicates.csv'
            path_post = f'rosetta_analysis/prospective_analysis/{antigen_to_key_to_pdbid[antigen]["post_neg"]}_raw_data_50_replicates.csv'
            print('\t', key, path_pre, path_post)
            
            df_raw_pre = pd.read_csv(path_pre)
            df_raw_pre['mutation'] = df_raw_pre['base_name'].apply(lambda x: x.split('_')[-1])
            df_stats_pre = compute_rosetta_stat(df_raw_pre, agg_stat)
            df_stats_pre['rosetta_delta_reu'] = df_stats_pre.loc[df_stats_pre['mutation'] == wt_mut][agg_stat].values[0] - df_stats_pre[agg_stat]

            df_raw_post = pd.read_csv(path_post)
            df_raw_post['mutation'] = df_raw_post['base_name'].apply(lambda x: x.split('_')[-1])
            df_stats_post = compute_rosetta_stat(df_raw_post, agg_stat)
            df_stats_post['rosetta_delta_reu'] = df_stats_post.loc[df_stats_post['mutation'] == wt_mut][agg_stat].values[0] - df_stats_post[agg_stat]

            for mut in pre_computed_mut_to_score:
                if mut not in df_stats_pre['mutation'].values:
                    print(f'Mutation {mut} not found in raw pre data for {antigen} {key}')
                elif mut not in df_stats_post['mutation'].values:
                    print(f'Mutation {mut} not found in raw post data for {antigen} {key}')
                else:
                    pre_computed_hit = pre_computed_mut_to_score[mut]
                    computed_score_pre = df_stats_pre.loc[df_stats_pre['mutation'] == mut]['rosetta_delta_reu'].values[0]
                    computed_score_post = df_stats_post.loc[df_stats_post['mutation'] == mut]['rosetta_delta_reu'].values[0]

                    computed_hit = (computed_score_pre > 0) and (computed_score_post < 0)

                    assert np.isclose(pre_computed_hit, computed_hit), f'Score mismatch for {mut} in {antigen} {key}: pre-computed {pre_computed_hit}, computed {computed_hit}'

        print()
        print()
