
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils import get_score_and_denom_for_matrix_type

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

model_version_list = ['hermes_py_050',
                      'hermes_py_050_ft_casp12_perc0p5_relaxed_pred',
                      'hermes_py_050_untrained_ft_mega_thermompnn_ddg_st',
                      'hermes_py_050_ft_mega_thermompnn_ddg_st',
                      ]

def make_key(aa1, aa2):
    return f'{aa1}->{aa2}'

if __name__ == '__main__':

    percentile_list = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]

    for model_version in tqdm(model_version_list):

        df = pd.read_csv(f'/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/results/{model_version}/test_targets-{model_version}-use_mt_structure=0.csv')

        # get all scores, compute global percentile
        abs_scores = np.abs(df['log_proba_mt__minus__log_proba_wt'].values)

        # stratify by surface vs core based on SASA (same as make_matrices_hermes.py)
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

        for percentile in percentile_list:

            matrix_type = f'ratio_of_abs_below_{percentile}_symmetric'

            # threshold is the percentile of ALL absolute scores, shared across regions
            score_p = np.percentile(abs_scores, percentile)

            os.makedirs(f'{matrix_type}/all/matrices', exist_ok=True)

            matrix_num = np.zeros((20, 20))
            matrix_denom = np.zeros((20, 20))

            for i, row in df.iterrows():

                variant = row['variant']
                aa_wt = variant[0]
                aa_mt = variant[-1]

                score = np.abs(row['log_proba_mt__minus__log_proba_wt']) < score_p
                denom = 1

                matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                if 'symmetric' in matrix_type:
                    # also add the symmetric entry
                    matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                    matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

            matrix = matrix_num / matrix_denom

            matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
            matrix_df.to_csv(f'{matrix_type}/all/matrices/{model_version}.csv')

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

                    score = np.abs(row['log_proba_mt__minus__log_proba_wt']) < score_p
                    denom = 1

                    matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                    matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                    if 'symmetric' in matrix_type:
                        # also add the symmetric entry
                        matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                        matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

                matrix = matrix_num / matrix_denom

                matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
                matrix_df.to_csv(f'{matrix_type}/{region}/matrices/{model_version}.csv')


