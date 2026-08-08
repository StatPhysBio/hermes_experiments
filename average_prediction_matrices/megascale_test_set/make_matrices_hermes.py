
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
    

if __name__ == '__main__':

    matrix_type_list = ['mean_all', 'mean_of_abs', 'mean_pred_stab', 'mean_pred_destab', 'mean_pred_stab_symmetric', 'mean_pred_destab_symmetric', 'mean_of_abs_symmetric']

    for matrix_type in matrix_type_list:

        print(f'Processing {matrix_type}...')

        os.makedirs(f'{matrix_type}/all/matrices', exist_ok=True)

        for model_version in tqdm(model_version_list):

            df = pd.read_csv(f'/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/results/{model_version}/test_targets-{model_version}-use_mt_structure=0.csv')

            matrix_num = np.zeros((20, 20))
            matrix_denom = np.zeros((20, 20))

            for i, row in df.iterrows():

                variant = row['variant']
                aa_wt = variant[0]
                aa_mt = variant[-1]

                raw_score = row['log_proba_mt__minus__log_proba_wt']

                score, denom = get_score_and_denom_for_matrix_type(raw_score, matrix_type)

                matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                if 'symmetric' in matrix_type:
                    # also add the symmetric entry
                    matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                    matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

            matrix = matrix_num / matrix_denom

            matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
            matrix_df.to_csv(f'{matrix_type}/all/matrices/{model_version}.csv')


            ## make them split by surface vs core based on SASA

            info_df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/structural_info.csv')

            info_df.rename(columns={'pdb': 'pdbid', 'chain': 'chainid'}, inplace=True)

            df['resnum'] = df['variant'].apply(lambda x: int(x[1:-1]))
            df = pd.merge(df, info_df, on=['pdbid', 'chainid', 'resnum'])

            sasa = df['sasa'].values

            masks = {}
            masks['core'] = sasa <= 1
            masks['in_between'] = np.logical_and(sasa > 1, sasa < 3)
            masks['surface'] = sasa >= 3

            for region in masks:

                os.makedirs(f'{matrix_type}/{region}/matrices', exist_ok=True)

                curr_df = df[masks[region]]

                matrix_num = np.zeros((20, 20))
                matrix_denom = np.zeros((20, 20))

                for i, row in curr_df.iterrows():

                    variant = row['variant']
                    aa_wt = variant[0]
                    aa_mt = variant[-1]

                    raw_score = row['log_proba_mt__minus__log_proba_wt']
                        
                    score, denom = get_score_and_denom_for_matrix_type(raw_score, matrix_type)

                    matrix_num[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += score
                    matrix_denom[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += denom

                    if 'symmetric' in matrix_type:
                        # also add the symmetric entry
                        matrix_num[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += score
                        matrix_denom[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += denom

                matrix = matrix_num / matrix_denom

                matrix_df = pd.DataFrame(matrix, index=list(AMINOACIDS), columns=list(AMINOACIDS))
                matrix_df.to_csv(f'{matrix_type}/{region}/matrices/{model_version}.csv')


