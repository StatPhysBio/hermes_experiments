
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

if __name__ == '__main__':

    percentile_list = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]

    df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/test_targets.csv')

    # get all scores, compute global percentile
    abs_scores = np.abs(-df['score'].values)

    print(np.max(abs_scores))

    # stratify by surface vs core based on SASA (same as make_matrices_neg_ddg.py)
    info_df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/structural_info.csv')
    info_df.rename(columns={'pdb': 'pdbid', 'chain': 'chainid'}, inplace=True)

    df_struct = df.copy()
    df_struct['resnum'] = df_struct['variant'].apply(lambda x: int(x[1:-1]))
    df_struct = pd.merge(df_struct, info_df, on=['pdbid', 'chainid', 'resnum'])

    sasa = df_struct['sasa'].values
    masks = {}
    masks['core'] = sasa <= 1
    masks['in_between'] = np.logical_and(sasa > 1, sasa < 3)
    masks['surface'] = sasa >= 3

    for percentile in tqdm(percentile_list):

        matrix_type = f'ratio_of_abs_below_{percentile}_symmetric'

        # threshold is the percentile of ALL absolute scores, shared across regions
        score_p = np.nanpercentile(abs_scores, percentile)

        print(percentile, score_p)

        os.makedirs(f'{matrix_type}/all/matrices', exist_ok=True)

        matrix_num = np.zeros((20, 20))
        matrix_denom = np.zeros((20, 20))

        for i, row in df.iterrows():

            variant = row['variant']
            aa_wt = variant[0]
            aa_mt = variant[-1]

            raw_score = -row['score']

            if not np.isnan(raw_score):

                score = np.abs(raw_score) < score_p
                denom = 1

                matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                if 'symmetric' in matrix_type:
                    # also add the symmetric entry
                    matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                    matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

        matrix = matrix_num / matrix_denom

        matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
        matrix_df.to_csv(f'{matrix_type}/all/matrices/neg_ddg.csv')

        ## same, but split by region

        for region in masks:

            os.makedirs(f'{matrix_type}/{region}/matrices', exist_ok=True)

            curr_df = df_struct[masks[region]]

            matrix_num = np.zeros((20, 20))
            matrix_denom = np.zeros((20, 20))

            for i, row in curr_df.iterrows():

                variant = row['variant']
                aa_wt = variant[0]
                aa_mt = variant[-1]

                raw_score = -row['score']

                if not np.isnan(raw_score):

                    score = np.abs(raw_score) < score_p
                    denom = 1

                    matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                    matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                    if 'symmetric' in matrix_type:
                        # also add the symmetric entry
                        matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                        matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

            matrix = matrix_num / matrix_denom

            matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
            matrix_df.to_csv(f'{matrix_type}/{region}/matrices/neg_ddg.csv')
