
import os
import numpy as np
import pandas as pd

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

OUT_DIR = 'num_mutations_per_pair'


def count_matrix(df):
    '''Symmetric 20x20 matrix counting mutations per amino-acid pair.
    Each mutation is added to both [wt, mt] and [mt, wt], matching how the
    *_symmetric matrices accumulate their denominators.'''
    mat = np.zeros((20, 20), dtype=int)
    for variant in df['variant']:
        aa_wt = variant[0]
        aa_mt = variant[-1]
        mat[AMINOACIDS.index(aa_wt), AMINOACIDS.index(aa_mt)] += 1
        mat[AMINOACIDS.index(aa_mt), AMINOACIDS.index(aa_wt)] += 1
    return mat


if __name__ == '__main__':

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/test_targets.csv')

    # stratify by surface vs core based on SASA (same as make_matrices_neg_ddg.py)
    info_df = pd.read_csv('/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/structural_info.csv')
    info_df.rename(columns={'pdb': 'pdbid', 'chain': 'chainid'}, inplace=True)

    df_struct = df.copy()
    df_struct['resnum'] = df_struct['variant'].apply(lambda x: int(x[1:-1]))
    df_struct = pd.merge(df_struct, info_df, on=['pdbid', 'chainid', 'resnum'])

    sasa = df_struct['sasa'].values
    strata = {}
    strata['all'] = df                                                   # full set
    strata['core'] = df_struct[sasa <= 1]
    strata['in_between'] = df_struct[np.logical_and(sasa > 1, sasa < 3)]
    strata['surface'] = df_struct[sasa >= 3]

    for stratum, stratum_df in strata.items():

        mat = count_matrix(stratum_df)

        mat_df = pd.DataFrame(mat, index=list(AMINOACIDS), columns=list(AMINOACIDS))
        out_path = os.path.join(OUT_DIR, f'{stratum}.csv')
        mat_df.to_csv(out_path)

        print(f'[{stratum}] {len(stratum_df)} mutations, {int(mat.sum() // 2)} pair-entries -> {out_path}')
