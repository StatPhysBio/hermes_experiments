
import os
import numpy as np
import pandas as pd

AMINOACIDS = 'ACDEFGHIKLMNPQRSTVWY'

ANTIGEN_TO_PDBID_PREFUSION = {
    'denv_e': '1oan',
    'ha': '7vdf',
    'hmpv_f': '5wb0',
    'rsv_f': '4jhw',
    'sars_cov_2': '6vsb',
}

ANTIGEN_TO_PDBID_POSTFUSION = {
    'denv_e': '1ok8',
    'hmpv_f': '5l1x',
    'rsv_f': '3rrr',
    'sars_cov_2': '8fdw',
}

if __name__ == '__main__':

    pre_or_post = 'post' # pre - post

    if pre_or_post == 'pre':
        ANTIGEN_TO_PDBID = ANTIGEN_TO_PDBID_PREFUSION
    else:
        ANTIGEN_TO_PDBID = ANTIGEN_TO_PDBID_POSTFUSION
    
    ANTIGENS = list(ANTIGEN_TO_PDBID.keys())

    for antigen in ANTIGENS:

        pdbid = ANTIGEN_TO_PDBID[antigen]
        
        mutations_df = pd.read_csv(f'{antigen}/mutations.csv')
        results_df = pd.read_csv(f'rosetta_data/{pdbid}_total_metrics.csv')

        results_df['wt_aa'] = results_df['base_name'].apply(lambda x: x.split('_')[-1][0])
        results_df['mt_aa'] = results_df['base_name'].apply(lambda x: x.split('_')[-1][-1])
        results_df['position'] = results_df['base_name'].apply(lambda x: int(x.split('_')[-1][1:-1]))

        extra_data = {'delta_score': [], 'rank_wt': [], 'rank_mt': []}
        for aa in AMINOACIDS:
            extra_data[f'score_{aa}'] = []
        

        for _, row in mutations_df.iterrows():

            # grab the scores for the mutation
            wt_aa = row['mutation'][0]
            mt_aa = row['mutation'][-1]
            position = int(row['mutation'][1:-1])

            aa_scores = []
            for aa in AMINOACIDS:
                score_aa = -results_df[
                    (results_df['wt_aa'] == wt_aa) &
                    (results_df['mt_aa'] == aa) &
                    (results_df['position'] == position)
                ]['top5_avg'].values[0] # higher is better
                aa_scores.append(score_aa)

            score_wt = aa_scores[AMINOACIDS.index(wt_aa)]
            score_mt = aa_scores[AMINOACIDS.index(mt_aa)]
            delta_score = score_mt - score_wt
            rank_wt = sum([1 for s in aa_scores if s > score_wt]) + 1
            rank_mt = sum([1 for s in aa_scores if s > score_mt]) + 1
            extra_data['delta_score'].append(delta_score)
            extra_data['rank_wt'].append(rank_wt)
            extra_data['rank_mt'].append(rank_mt)
            for i, aa in enumerate(AMINOACIDS):
                extra_data[f'score_{aa}'].append(aa_scores[i])
        
        for key, values in extra_data.items():
            mutations_df[key] = values

        mutations_df.to_csv(f'{antigen}/results/rosetta{"_postfusion" if pre_or_post == "post" else ""}.csv', index=False)


            

