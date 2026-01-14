
import os
import numpy as np
import pandas as pd
import re

AMINOACIDS = 'GPCAVILMFYWSTNQRHKDE'

BLOSUM62 = {
    'C': {'C': 9, 'S': -1, 'T': -1, 'A': 0, 'G': -3, 'P': -3, 'D': -3, 'E': -4, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': -2, 'Y': -2, 'F': -2},
    'S': {'C': -1, 'S': 4, 'T': 1, 'A': 1, 'G': 0, 'P': -1, 'D': 0, 'E': 0, 'Q': 0, 'N': 1, 'H': -1, 'R': -1, 'K': 0, 'M': -1, 'I': -2, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -2},
    'T': {'C': -1, 'S': 1, 'T': 5, 'A': 0, 'G': -2, 'P': -1, 'D': -1, 'E': -1, 'Q': -1, 'N': 0, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -2, 'Y': -2, 'F': -2},
    'A': {'C': 0, 'S': 1, 'T': 0, 'A': 4, 'G': 0, 'P': -1, 'D': -2, 'E': -1, 'Q': -1, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -3, 'Y': -2, 'F': -2},
    'G': {'C': -3, 'S': 0, 'T': -2, 'A': 0, 'G': 6, 'P': -2, 'D': -1, 'E': -2, 'Q': -2, 'N': 0, 'H': -2, 'R': -2, 'K': -2, 'M': -3, 'I': -4, 'L': -4, 'V': -3, 'W': -2, 'Y': -3, 'F': -3},
    'P': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': 7, 'D': -1, 'E': -1, 'Q': -1, 'N': -1, 'H': -2, 'R': -2, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -4, 'Y': -3, 'F': -4},
    'D': {'C': -3, 'S': 0, 'T': -1, 'A': -2, 'G': -1, 'P': -1, 'D': 6, 'E': 2, 'Q': 0, 'N': 1, 'H': -1, 'R': -2, 'K': -1, 'M': -3, 'I': -3, 'L': -4, 'V': -3, 'W': -4, 'Y': -3, 'F': -3},
    'E': {'C': -4, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 2, 'E': 5, 'Q': 2, 'N': 0, 'H': 0, 'R': 0, 'K': 1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'Q': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 0, 'E': 2, 'Q': 5, 'N': 0, 'H': 0, 'R': 1, 'K': 1, 'M': 0, 'I': -3, 'L': -2, 'V': -2, 'W': -2, 'Y': -1, 'F': -3},
    'N': {'C': -3, 'S': 1, 'T': 0, 'A': -2, 'G': 0, 'P': -2, 'D': 1, 'E': 0, 'Q': 0, 'N': 6, 'H': 1, 'R': 0, 'K': 0, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -4, 'Y': -2, 'F': -3},
    'H': {'C': -3, 'S': -1, 'T': -2, 'A': -2, 'G': -2, 'P': -2, 'D': -1, 'E': 0, 'Q': 0, 'N': 1, 'H': 8, 'R': 0, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -2, 'Y': 2, 'F': -1},
    'R': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': -2, 'D': -2, 'E': 0, 'Q': 1, 'N': 0, 'H': 0, 'R': 5, 'K': 2, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': -3, 'Y': -2, 'F': -3},
    'K': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': -1, 'E': 1, 'Q': 1, 'N': 0, 'H': -1, 'R': 2, 'K': 5, 'M': -1, 'I': -3, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'M': {'C': -1, 'S': -1, 'T': -1, 'A': -1, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': 0, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': 5, 'I': 1, 'L': 2, 'V': 1, 'W': -1, 'Y': -1, 'F': 0},
    'I': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': 1, 'I': 4, 'L': 2, 'V': 3, 'W': -3, 'Y': -1, 'F': 0},
    'L': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -4, 'E': -3, 'Q': -2, 'N': -3, 'H': -3, 'R': -2, 'K': -2, 'M': 2, 'I': 2, 'L': 4, 'V': 1, 'W': -2, 'Y': -1, 'F': 0},
    'V': {'C': -1, 'S': -2, 'T': 0, 'A': 0, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': -2, 'N': -3, 'H': -3, 'R': -3, 'K': -2, 'M': 1, 'I': 3, 'L': 1, 'V': 4, 'W': -3, 'Y': -1, 'F': -1},
    'W': {'C': -2, 'S': -3, 'T': -2, 'A': -3, 'G': -2, 'P': -4, 'D': -4, 'E': -3, 'Q': -2, 'N': -4, 'H': -2, 'R': -3, 'K': -3, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': 11, 'Y': 2, 'F': 1},
    'Y': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -3, 'D': -3, 'E': -2, 'Q': -1, 'N': -2, 'H': 2, 'R': -2, 'K': -2, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': 2, 'Y': 7, 'F': 3},
    'F': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -4, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -1, 'R': -3, 'K': -3, 'M': 0, 'I': 0, 'L': 0, 'V': -1, 'W': 1, 'Y': 3, 'F': 6}
}

HERMES_MODEL_TO_LATEX_NAME = {
    'proteinmpnn_v_48_002': '\proteinmpnn',
    'proteinmpnn_v_48_030': '\proteinmpnnNoise',

    'hermes_bp_000': '\HERMESBp',
    'hermes_bp_000_ft_ros_ddg_st': '\HERMESBpFtRos',
    'hermes_bp_000_ft_cdna117k_ddg_st': '\HERMESBpFtCdna',

    'hermes_bp_050': '\HERMESBpNoise',
    'hermes_bp_050_ft_ros_ddg_st': '\HERMESBpNoiseFtRos',
    'hermes_bp_050_ft_cdna117k_ddg_st': '\HERMESBpNoiseFtCdna',

    'hermes_py_000': '\HERMESPy',
    'hermes_py_000_ft_ros_ddg_st': '\HERMESPyFtRos',
    'hermes_py_000_ft_cdna117k_ddg_st': '\HERMESPyFtCdna',
    'hermes_py_000_ft_mega_thermompnn_ddg_st': '\HERMESPyFtMega',

    'hermes_py_000_ft_cdna117k_relaxed_pred': '\HERMESPyRelaxed',
    'hermes_py_050_ft_cdna117k_relaxed_pred': '\HERMESPyNoiseRelaxed',

    'hermes_py_000_ft_casp12_perc0p5_relaxed_pred': '\HERMESPyRelaxed',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': '\HERMESPyNoiseRelaxed',

    'hermes_py_050': '\HERMESPyNoise',
    'hermes_py_050_ft_ros_ddg_st': '\HERMESPyNoiseFtRos',
    'hermes_py_050_ft_cdna117k_ddg_st': '\HERMESPyNoiseFtCdna',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': '\HERMESPyNoiseFtMega',

    'hermes_py_000_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st': '\HERMESPyFtRelaxedFtCdna',
    'hermes_py_050_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st': '\HERMESPyNoiseFtRelaxedFtCdna',

    'thermompnn': '\Thermompnn',
    'rosetta': 'Rosetta',
}

def annotate_table(latex_str: str) -> str:
    """
    Annotate LaTeX table cells of the form n1/n2 according to the rules:

    - prepend \yellowl if n1 > n2 and n1 <= 3
    - prepend \greenl  if n1 < n2 and n1 > 3 and n1 <= 6
    - prepend \green   if n1 < n2 and n1 <= 3
    - leave unchanged otherwise
    """

    def replacer(match):
        n1, n2 = int(match.group(1)), int(match.group(2))
        if n1 > n2 and n1 <= 3:
            return r"\yellowl " + match.group(0)
        elif n1 < n2 and (n1 > 3 and n1 <= 6):
            return r"\greenl " + match.group(0)
        elif n1 < n2 and n1 <= 3:
            return r"\green " + match.group(0)
        else:
            return match.group(0)

    return re.sub(r"\b(\d+) - (\d+)\b", replacer, latex_str)


def get_aminoacids_scores(model, row):
    if 'hermes' in model:
        pattern = 'logit_{aa}'
    elif 'proteinmpnn' in model:
        pattern = 'log_p_{aa}'
    elif 'rosetta' in model:
        pattern = 'score_{aa}'
    elif 'thermompnn' in model:
        pattern = 'ddG_pred_{aa}'
    else:
        raise ValueError()

    aa_scores = [row[pattern.format(aa=aa)] for aa in AMINOACIDS]

    if model == 'thermompnn':
        aa_scores = [-s for s in aa_scores]

    return aa_scores, pattern


def normalize_by_average_prediction__fn(df, model):

    avg_scores_matrix_df = pd.read_csv(f"/gscratch/stf/gvisan01/hermes_inference/experiments/average_prediction_matrices/T2837_all_sites/mean_all/all/matrices/{model}.csv", index_col=0)

    def transform_row(row):
        new_row = row.copy()

        wt_aa = row['mutation'][0]
        mt_aa = row['mutation'][-1]
        aa_scores, pattern = get_aminoacids_scores(model, row)
        base_aa_scores = avg_scores_matrix_df.loc[wt_aa].values
        aa_scores_normalized = np.array(aa_scores) - base_aa_scores

        # compute ranks with normalized scores
        sorted_indices = np.argsort(aa_scores_normalized)[::-1]
        ranks = np.empty_like(sorted_indices)
        ranks[sorted_indices] = np.arange(len(aa_scores_normalized)) + 1
        rank_wt = ranks[np.where(np.array(list(AMINOACIDS)) == wt_aa)[0][0]]
        rank_mt = ranks[np.where(np.array(list(AMINOACIDS)) == mt_aa)[0][0]]

        for i, aa in enumerate(list(AMINOACIDS)):
            new_row[pattern.format(aa=aa)] = aa_scores[i]
        new_row['rank_wt'] = rank_wt
        new_row['rank_mt'] = rank_mt
        new_row['delta_logit'] = aa_scores_normalized[AMINOACIDS.index(mt_aa)] - aa_scores_normalized[AMINOACIDS.index(wt_aa)]

        return new_row
    
    return df.apply(transform_row, axis=1)


normalize_by_average_prediction = False

if normalize_by_average_prediction:
    normalize_by_average_prediction__str = '__normalized_by_average_prediction'
else:
    normalize_by_average_prediction__str = ''


models = ['rosetta', 'proteinmpnn_v_48_030', 'thermompnn', 'hermes_py_050', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_cdna117k_ddg_st', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

## initialized csv file
final_df_dict = {'antigen name': [], 'stabilized name': [], 'mutation': [], 'B62 score': [], 'B62 rank': []}

for model in models:
    final_df_dict[model] = []

for antigen_name in ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']:

    results_dir = f'{antigen_name}/results'

    # get dfs
    dfs = {}
    for model in models:
        dfs[model] = pd.read_csv(os.path.join(results_dir, f'{model}.csv'))

        if normalize_by_average_prediction and model not in {'rosetta'}:
            dfs[model] = normalize_by_average_prediction__fn(dfs[model], model)
    
    ## sort the rows of each df stabily, first by mutation, then by label
    for model in models:
        dfs[model]['resnum'] = dfs[model]['mutation'].apply(lambda mut: int(mut[1:-1]))
        dfs[model] = dfs[model].sort_values(by=['resnum'], ascending=[True]).reset_index(drop=True)
        dfs[model] = dfs[model].drop('resnum', axis=1)
        dfs[model] = dfs[model].sort_values(by=['label'], ascending=[True]).reset_index(drop=True)
        # print()
        # print(dfs[model])
        # print()

    for i, model in enumerate(models):

        # get df for this model
        df = dfs[model]

        if i == 0: # the things we want to add only once
            final_df_dict['antigen name'].extend([antigen_name] * len(df))
            final_df_dict['stabilized name'].extend(list(map(lambda x : 'SC12' if x == 'SC.10' else x, df['label'].tolist())))
            final_df_dict['mutation'].extend(df['mutation'].tolist())
            
            # compute rank of mt according to BLOSUM62
            b62_scores = [BLOSUM62[mut[0]][aa] for mut in df['mutation'].tolist() for aa in AMINOACIDS]
            b62_scores_matrix = np.array(b62_scores).reshape(len(df), len(AMINOACIDS))
            sorted_indices = np.argsort(b62_scores_matrix, axis=1)[:, ::-1]
            ranks = np.empty_like(sorted_indices)
            ranks[np.arange(len(df))[:, None], sorted_indices] = np.arange(len(AMINOACIDS)) + 1
            rank_mt_list = []
            for mut in df['mutation'].tolist():
                mt_aa = mut[-1]
                rank_mt = ranks[len(rank_mt_list), np.where(np.array(list(AMINOACIDS)) == mt_aa)[0][0]]
                rank_mt_list.append(rank_mt)
            
            score_mt_list = [BLOSUM62[mut[0]][mut[-1]] for mut in df['mutation'].tolist()]

            score_rank_mt_list = [f"{int(score)} ; {int(rank)}" for score, rank in zip(score_mt_list, rank_mt_list)]
            
            final_df_dict['B62 score'].extend(score_rank_mt_list) # score_mt_list
            final_df_dict['B62 rank'].extend(rank_mt_list) # score_mt_list


        final_df_dict[model].extend([str(row["rank_wt"]) + r' $\rightarrow$ ' + str(row["rank_mt"]) for _, row in df.iterrows()])

# add rows with results

num_mutations = len(final_df_dict[models[0]])

models = ['B62 rank'] + models

strong, moderate, weak = [], [], []
for model in models:

    if model == 'B62 rank':
        mt_ranks = [int(x) for x in final_df_dict[model]]
        num_strong = sum(1 for rank in mt_ranks if rank <= 3)
        num_moderate = sum(1 for rank in mt_ranks if rank <= 6)
        num_weak = num_moderate # dummy
    else:
        ranks_list = final_df_dict[model]
        num_strong, num_moderate, num_weak = 0, 0, 0
        for ranks in ranks_list:
            mt_rank = int(ranks.split(r' $\rightarrow$ ')[1])
            wt_rank = int(ranks.split(r' $\rightarrow$ ')[0])

            if mt_rank < wt_rank:
                num_weak += 1
                if mt_rank <= 6:
                    num_moderate += 1
                if mt_rank <= 3:
                    num_strong += 1
    
    strong.append(num_strong)
    moderate.append(num_moderate)
    weak.append(num_weak)

    if model != 'B62 rank':
        final_df_dict[model].append(f'{num_strong}/{num_mutations}')
        final_df_dict[model].append(f'{num_moderate}/{num_mutations}')
        final_df_dict[model].append(f'{num_weak}/{num_mutations}')

final_df_dict['antigen name'].extend(['', '', ''])
final_df_dict['stabilized name'].extend(['', '', ''])
final_df_dict['mutation'].extend(['', '', ''])
final_df_dict['B62 rank'].extend(['', '', ''])
final_df_dict['B62 score'].extend(['strongly', 'at least moderately', 'at least weakly'])


for key in final_df_dict:
    print(key, len(final_df_dict[key]))

final_df = pd.DataFrame(final_df_dict)

## add mutation types
df_mut_types = pd.read_csv('antigen_mutation_types.csv')
final_df = pd.merge(final_df, df_mut_types, how='left', on='mutation')

final_df.to_csv(f'antigen_table{normalize_by_average_prediction__str}.csv', index=False)



## compute p-values
import numpy as np
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests


max_mt_rank_to_xs = {
    3: np.array(strong),
    6: np.array(moderate),
    20: np.array(weak)
}

n = num_mutations

def get_p(max_mt_rank):
    num = np.sum(np.arange(19, 19 - max_mt_rank, -1))
    denom = 19 * 20
    return np.sum(num) / denom

def get_binom_pvalue(x, n, p):
    return 1 - binom.cdf(x - 1, n, p)

significance_arrays = []
pvs_corrected_arrays = []
for max_mt_rank, xs in max_mt_rank_to_xs.items():
    print(f'max mt rank: {max_mt_rank}')

    p = get_p(max_mt_rank)

    pvs = [get_binom_pvalue(x, n, p) for x in xs]

    # Holm–Bonferroni correction
    _, pvs_corrected, _, _ = multipletests(pvs, alpha=0.05, method="holm")

    print(pvs_corrected)

    is_significant = pvs_corrected <= 0.05

    significance_arrays.append(is_significant)
    pvs_corrected_arrays.append(pvs_corrected)

# save p-values to tsv
pvals_df_dict = {'model': models}
for i, max_mt_rank in enumerate(max_mt_rank_to_xs.keys()):
    pvals_df_dict[f'p_value_corrected_max_mt_rank_{max_mt_rank}'] = pvs_corrected_arrays[i].tolist()
pvals_df = pd.DataFrame(pvals_df_dict)
pvals_df.to_csv(f'antigen_table_pvalues_against_random{normalize_by_average_prediction__str}.tsv', sep='\t', index=False)


## now compute p-value of each model against blosum62
blosum62_strong = strong[0]
blosum62_moderate = moderate[0]

significance_arrays_vs_blosum62 = []
pvs_corrected_arrays_vs_blosum62 = []
for i, (max_mt_rank, xs) in enumerate(max_mt_rank_to_xs.items()):
    if max_mt_rank == 20:
        continue # skip weak
    print(f'max mt rank vs blosum62: {max_mt_rank}')

    pvs_vs_blosum62 = []
    for x in xs:
        # compute p-value of getting at least x successes when the null hypothesis is that the success probability is that of blosum62
        if max_mt_rank == 3:
            p_blosum62 = blosum62_strong / n
        elif max_mt_rank == 6:
            p_blosum62 = blosum62_moderate / n

        pvs_vs_blosum62.append(get_binom_pvalue(x, n, p_blosum62))

    # Holm–Bonferroni correction
    _, pvs_corrected_vs_blosum62, _, _ = multipletests(pvs_vs_blosum62, alpha=0.05, method="holm")

    print(pvs_corrected_vs_blosum62)

    is_significant_vs_blosum62 = pvs_corrected_vs_blosum62 <= 0.05

    significance_arrays_vs_blosum62.append(is_significant_vs_blosum62)
    pvs_corrected_arrays_vs_blosum62.append(pvs_corrected_vs_blosum62)

# save p-values to tsv
pvals_df_dict = {'model': models}
for i, max_mt_rank in enumerate(max_mt_rank_to_xs.keys()):
    if max_mt_rank == 20:
        continue # skip weak
    pvals_df_dict[f'p_value_corrected_max_mt_rank_{max_mt_rank}'] = pvs_corrected_arrays_vs_blosum62[i].tolist()
pvals_df = pd.DataFrame(pvals_df_dict)
pvals_df.to_csv(f'antigen_table_pvalues_against_blosum62{normalize_by_average_prediction__str}.tsv', sep='\t', index=False)



## make summary results barplot, do it here so we have the significance results
import matplotlib.pyplot as plt
import matplotlib.cm as cm

color_list = cm.get_cmap('tab20').colors
# color_list = plt.get_cmap('tab20').colors

blue = color_list[0]
blue_light = color_list[1]
orange = color_list[2]
orange_light = color_list[3]
green = color_list[4]
green_light = color_list[5]
red = color_list[6]
red_light = color_list[7]
purple = color_list[8]
purple_light = color_list[9]
brown = color_list[10]
brown_light = color_list[11]
pink = color_list[12]
pink_light = color_list[13]
gray = color_list[14]
gray_light = color_list[15]
olive = color_list[16]
olive_light = color_list[17]
cyan = color_list[18]
cyan_light = color_list[19]

MODEL_TO_COLOR = {
    'thermompnn': brown,

    'proteinmpnn_v_48_030': gray,

    'hermes_py_050': blue,
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': red,
    'hermes_py_050_ft_cdna117k_ddg_st': purple,
    'hermes_py_050_ft_mega_thermompnn_ddg_st': cyan, # orange,

    'rosetta': orange,

    'B62 rank': pink,
}

MODEL_TO_PRETTY_NAME = {
    'thermompnn': 'ThermoMPNN (+ Megascale)',

    'proteinmpnn_v_48_030': 'ProteinMPNN 0.30',

    'hermes_py_050': 'HERMES'+r'-$\mathit{fixed}$ 0.50',
    'hermes_py_050_ft_casp12_perc0p5_relaxed_pred': 'HERMES'+r'-$\mathit{amortized}$ 0.50',
    'hermes_py_050_ft_cdna117k_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+' + cDNA117k',
    'hermes_py_050_ft_mega_thermompnn_ddg_st': 'HERMES'+r'-$\mathit{fixed}$ 0.50'+' + Megascale',

    'rosetta': r'Rosetta$^\dagger$',

    'B62 rank': 'BLOSUM62',
}

# models_for_plot = models # just change this to contain any sequence of models we want to make the plot for
models_for_plot = ['B62 rank', 'rosetta', 'proteinmpnn_v_48_030', 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'hermes_py_050_ft_mega_thermompnn_ddg_st']

strong_successes, moderate_successes, weak_successes = [], [], []
strong_significant, moderate_significant, weak_significant = [], [], []
strong_significant_vs_blosum62, moderate_significant_vs_blosum62 = [], []
for _, model in enumerate(models_for_plot):

    # if model == 'B62 rank':

    #     mt_ranks = [int(x) for x in final_df_dict[model][:-3]]
    #     strong_success = np.sum(np.array(mt_ranks) <= 3)
    #     moderate_success = np.sum(np.array(mt_ranks) <= 6)

    #     strong_successes.append(strong_success)
    #     moderate_successes.append(moderate_success)
    #     weak_successes.append(moderate_success) # dummy

    #     strong_significant.append(False) # dummy
    #     moderate_significant.append(False) # dummy
    #     weak_significant.append(False) # dummy
    # else:
    idx = models.index(model)
    strong_successes.append(strong[idx])
    moderate_successes.append(moderate[idx])
    weak_successes.append(weak[idx])

    strong_significant.append(significance_arrays[0][idx])
    moderate_significant.append(significance_arrays[1][idx])
    weak_significant.append(significance_arrays[2][idx])

    strong_significant_vs_blosum62.append(significance_arrays_vs_blosum62[0][idx])
    moderate_significant_vs_blosum62.append(significance_arrays_vs_blosum62[1][idx])
    # weak_significant_vs_blosum62.append(significance_arrays_vs_blosum62[2][idx])

colors = [MODEL_TO_COLOR[model] for model in models_for_plot]

fontsize = 16

## horizontal barplot

plt.figure(figsize=(10, len(models_for_plot)*0.9))
    
bars = plt.barh(models_for_plot, strong_successes, color=colors, hatch='//', label='strongly suggested')
# add annotations
for i, bar in enumerate(bars):
    width = bar.get_width()
    y = bar.get_y() + bar.get_height() / 2
    if strong_significant[i]:
        plt.text(
            width + 0.2,   # a little to the right of the bar
            y,             # centered vertically
            "*", # f"{int(width)} / {num_mutations}",
            va='center',
            ha='left',
            fontsize=fontsize+1
        )

moderate_successes_minus_strong = np.array(moderate_successes) - np.array(strong_successes)
bars = plt.barh(models_for_plot, moderate_successes_minus_strong, left=strong_successes, color=colors, hatch='..', label='moderately suggested')
# add annotations
for i, bar in enumerate(bars):
    width = bar.get_width() + strong_successes[i]
    y = bar.get_y() + bar.get_height() / 2
    if moderate_significant[i]:
        plt.text(
            width + 0.2,   # a little to the right of the bar
            y,             # centered vertically
            "*", # f"{int(width)} / {num_mutations}",
            va='center',
            ha='left',
            fontsize=fontsize+1
        )

weak_successes_minus_strong_and_moderate = np.array(weak_successes) - np.array(moderate_successes)
bars = plt.barh(models_for_plot, weak_successes_minus_strong_and_moderate, left=np.array(moderate_successes), color=colors, hatch='', label='weakly suggested')
# add annotations
for i, bar in enumerate(bars):
    width = bar.get_width() + moderate_successes[i]
    y = bar.get_y() + bar.get_height() / 2
    if weak_significant[i]:
        plt.text(
            width + 0.2,   # a little to the right of the bar
            y,             # centered vertically
            "*", # f"{int(width)} / {num_mutations}",
            va='center',
            ha='left',
            fontsize=fontsize+1
        )

plt.grid(axis='x', ls='--')
plt.xlim(0, num_mutations)
plt.xticks(fontsize=fontsize+1)
plt.xlabel(f'number of correctly suggested\nstabilizing mutations (out of 33)', fontsize=fontsize+3)
plt.yticks(np.arange(len(models_for_plot)), [MODEL_TO_PRETTY_NAME[model] for model in models_for_plot], fontsize=fontsize+1)
plt.tight_layout()
os.makedirs('plots', exist_ok=True)
plt.savefig(f'plots/summary_recovery{normalize_by_average_prediction__str}.png')
plt.savefig(f'plots/summary_recovery{normalize_by_average_prediction__str}.pdf')
plt.close()


## vertical barplot

plt.figure(figsize=(len(models_for_plot)*0.9, 9))

# --- Strongly suggested bars ---
bars = plt.bar(
    models_for_plot,
    strong_successes,
    color=colors,
    hatch='//',
    label='strongly suggested'
)

# add annotations for strong bars
for i, bar in enumerate(bars):
    height = bar.get_height()

    x = bar.get_x() + bar.get_width() / 2

    if strong_significant[i]:
        plt.text(
            x,              # centered horizontally
            height + 0.00,   # a little above the bar
            "*",
            ha='right',
            va='bottom',
            fontsize=fontsize+1
        )
    
    if strong_significant_vs_blosum62[i]:
        plt.text(
            x,              # centered horizontally
            height + 0.00,   # a little above the bar
            "#",
            ha='left',
            va='bottom',
            fontsize=fontsize+1
        )
    

# --- Moderately suggested bars stacked on top ---
moderate_successes_minus_strong = np.array(moderate_successes) - np.array(strong_successes)
bars = plt.bar(
    models_for_plot,
    moderate_successes_minus_strong,
    bottom=strong_successes,
    color=colors,
    hatch='..',
    label='moderately suggested'
)

# add annotations for moderate bars
for i, bar in enumerate(bars):
    height = bar.get_height() + strong_successes[i]
    x = bar.get_x() + bar.get_width() / 2
    if moderate_significant[i]:
        plt.text(
            x, 
            height + 0.00,
            "*",
            ha='right',
            va='bottom',
            fontsize=fontsize+1
        )

    if moderate_significant_vs_blosum62[i]:
        plt.text(
            x,              # centered horizontally
            height + 0.00,   # a little above the bar
            "#",
            ha='left',
            va='bottom',
            fontsize=fontsize+1
        )


# --- Weakly suggested bars stacked on top ---
weak_successes_minus_strong_and_moderate = np.array(weak_successes) - np.array(moderate_successes)
bars = plt.bar(
    models_for_plot,
    weak_successes_minus_strong_and_moderate,
    bottom=np.array(moderate_successes),
    color=colors,
    hatch='',
    label='weakly suggested'
)

# add annotations for weak bars
for i, bar in enumerate(bars):
    height = bar.get_height() + moderate_successes[i]
    x = bar.get_x() + bar.get_width() / 2
    if weak_significant[i]:
        plt.text(
            x, 
            height + 0.00,
            "*",
            ha='right',
            va='bottom',
            fontsize=fontsize+1
        )

# --- Axes and formatting ---
plt.grid(axis='y', ls='--')
plt.ylim(0, num_mutations)
plt.yticks(fontsize=fontsize+1)
plt.ylabel(f'number of correctly suggested\nstabilizing mutations (out of 33)', fontsize=fontsize+3)
plt.xticks(np.arange(len(models_for_plot)), [MODEL_TO_PRETTY_NAME[model] for model in models_for_plot], rotation=70, ha='right', fontsize=fontsize+1)
plt.tight_layout()
os.makedirs('plots', exist_ok=True)
plt.savefig(f'plots/summary_recovery__vertical{normalize_by_average_prediction__str}.png')
plt.savefig(f'plots/summary_recovery__vertical{normalize_by_average_prediction__str}.pdf')
plt.close()


## make legend

from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerBase

# --- Custom handler to render text as legend marker ---
class TextHandler(HandlerBase):
    def __init__(self, text, **kwargs):
        super().__init__(**kwargs)
        self.text = text

    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        from matplotlib.text import Text
        txt = Text(
            x=xdescent + width / 2,
            y=ydescent + height / 2,
            text=self.text,
            fontsize=fontsize+5,
            ha='center',
            va='center',
            transform=trans
        )
        return [txt]

# Define legend elements
legend_elements = [
    Patch(facecolor='none', edgecolor='black', hatch='///', label=r"$r_{\text{mt}} \leq 3$"),
    Patch(facecolor='none', edgecolor='black', hatch='...', label=r"$3 < r_{\text{mt}} \leq 6$"),
    Patch(facecolor='none', edgecolor='black', label=r"$r_{\text{mt}} > 6$"),
    '*',
    '#',
]

# Create a figure just for the legend (or use an existing Axes)
fig, ax = plt.subplots(figsize=(4, 2.5))
ax.legend(
    handles=legend_elements,
    labels=[r"$r_{\text{mt}} \leq 3$", r"$3 < r_{\text{mt}} \leq 6$", r"$r_{\text{mt}} > 6$", "p-val < 0.05\nvs. random", "p-val < 0.05\nvs. BLOSUM62"],
    handler_map={"*": TextHandler("*"), "#": TextHandler("#")},
    loc='center',
    frameon=True,
    fontsize=14,
    ncol=1,
)
ax.axis('off')  # hide axes if it's a standalone legend

plt.tight_layout()
plt.savefig(f'plots/summary_recovery__legend.png')
plt.savefig(f'plots/summary_recovery__legend.pdf')
plt.close()


# Create a figure just for the legend (or use an existing Axes)
fig, ax = plt.subplots(figsize=(12, 1.2))
ax.legend(
    handles=legend_elements,
    labels=[r"$r_{\text{mt}} \leq 3$", r"$3 < r_{\text{mt}} \leq 6$", r"$r_{\text{mt}} > 6$", "p-val < 0.05\nvs. random", "p-val < 0.05\nvs. BLOSUM62"],
    handler_map={"*": TextHandler("*"), "#": TextHandler("#")},
    loc='center',
    frameon=True,
    fontsize=14,
    ncol=len(legend_elements),
)
ax.axis('off')  # hide axes if it's a standalone legend

plt.tight_layout()
plt.savefig(f'plots/summary_recovery__legend_flat.png')
plt.savefig(f'plots/summary_recovery__legend_flat.pdf')
plt.close()


## make legend of models to show only
legend_elements_models = [Patch(facecolor=MODEL_TO_COLOR[model], label=MODEL_TO_PRETTY_NAME[model]) for model in models_for_plot]
# Create a figure just for the legend (or use an existing Axes)
fig, ax = plt.subplots(figsize=(12, 2))
ax.legend(
    handles=legend_elements_models,
    loc='center',
    frameon=True,
    fontsize=14,
    ncol=3,
)
ax.axis('off')  # hide axes if it's a standalone legend
plt.tight_layout()
plt.savefig(f'plots/summary_recovery__legend_models.png')
plt.savefig(f'plots/summary_recovery__legend_models.pdf')
plt.close()



## now same figure, but for subsets of mutations only

def barplot_subset_of_mutations(final_df, subset_name):

    if subset_name != 'synergistic':
        subset_df = final_df.loc[final_df['mutation type'] == subset_name]
        subset_df = subset_df.loc[subset_df['synergistic'] == False] # exclude synergistic mutations
    else:
        subset_df = final_df.loc[final_df['synergistic'] == True]

    strong_subset, moderate_subset, weak_subset = [], [], []
    for model in models_for_plot:
        if model == 'B62 rank':
            strong = sum([int(x) <= 3 for x in subset_df[model].values])
            moderate = sum([int(x) <= 6 for x in subset_df[model].values])
            strong_subset.append(strong)
            moderate_subset.append(moderate)
            weak_subset.append(moderate) # dummy
        else:
            strong_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) and int(x.split(r" $\rightarrow$ ")[1]) <= 3 for x in subset_df[model].values]))
            moderate_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) and int(x.split(r" $\rightarrow$ ")[1]) <= 6 for x in subset_df[model].values]))
            weak_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) for x in subset_df[model].values]))

    max_mt_rank_to_xs = {
        3: np.array(strong_subset),
        6: np.array(moderate_subset),
        20: np.array(weak_subset),
    }

    n = len(subset_df)

    significance_arrays_subset = []
    for max_mt_rank, xs in max_mt_rank_to_xs.items():
        # print(f'max mt rank: {max_mt_rank}')

        p = get_p(max_mt_rank)

        pvs = [get_binom_pvalue(x, n, p) for x in xs]

        # Holm–Bonferroni correction
        _, pvs_corrected, _, _ = multipletests(pvs, alpha=0.05, method="holm")

        # print(pvs_corrected)

        is_significant = pvs_corrected <= 0.05

        significance_arrays_subset.append(is_significant)


    fontsize = 16
    plt.figure(figsize=(9, len(models_for_plot)*0.9))
        
    bars = plt.barh(models_for_plot, strong_subset, color=colors, hatch='//', label='strongly suggested')
    # add annotations
    for i, bar in enumerate(bars):
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        if significance_arrays_subset[0][i]:
            plt.text(
                width + 0.12,   # a little to the right of the bar
                y,             # centered vertically
                "*", # f"{int(width)} / {num_mutations}",
                va='center',
                ha='left',
                fontsize=fontsize+1
            )

    moderate_successes_minus_strong_subset = np.array(moderate_subset) - np.array(strong_subset)
    bars = plt.barh(models_for_plot, moderate_successes_minus_strong_subset, left=strong_subset, color=colors, hatch='..', label='moderately suggested')
    # add annotations
    for i, bar in enumerate(bars):
        width = bar.get_width() + strong_subset[i]
        y = bar.get_y() + bar.get_height() / 2
        if significance_arrays_subset[1][i]:
            plt.text(
                width + 0.12,   # a little to the right of the bar
                y,             # centered vertically
                "*", # f"{int(width)} / {num_mutations}",
                va='center',
                ha='left',
                fontsize=fontsize+1
            )

    # --- Weakly suggested bars stacked on top ---
    weak_successes_minus_strong_and_moderate = np.array(weak_subset) - np.array(moderate_subset)
    bars = plt.barh(
        models_for_plot,
        weak_successes_minus_strong_and_moderate,
        left=np.array(moderate_subset),
        color=colors,
        hatch='',
        label='weakly suggested'
    )

    # add annotations for weak bars
    for i, bar in enumerate(bars):
        width = bar.get_width() + moderate_subset[i]
        y = bar.get_y() + bar.get_height() / 2
        if significance_arrays_subset[2][i]:
            plt.text(
                width + 0.12,
                y, 
                "*",
                va='center',
                ha='left',
                fontsize=fontsize+1
            )

    plt.grid(axis='x', ls='--')
    plt.xlim(0, n)
    plt.xticks(fontsize=fontsize+1)
    plt.xlabel('number of suggested stabilizing\n' + rf'$\bf {subset_name}$ mutations (out of {n})', fontsize=fontsize+3)
    plt.yticks(np.arange(len(models_for_plot)), [MODEL_TO_PRETTY_NAME[model] for model in models_for_plot], fontsize=fontsize+1)
    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig(f'plots/summary_{subset_name}{normalize_by_average_prediction__str}.png')
    plt.savefig(f'plots/summary_{subset_name}{normalize_by_average_prediction__str}.pdf')
    plt.close()


final_df = final_df[final_df["antigen name"] != ""].copy()
barplot_subset_of_mutations(final_df, 'proline')
barplot_subset_of_mutations(final_df, 'cavity-filling')
barplot_subset_of_mutations(final_df, 'electrostatic')
barplot_subset_of_mutations(final_df, 'synergistic')


## now put them all in the same figure

def barplot_subset_of_mutations_in_ax(final_df, subset_name, ax, show_ylabel=True):

    if subset_name != 'synergistic':
        subset_df = final_df.loc[final_df['mutation type'] == subset_name]
        subset_df = subset_df.loc[subset_df['synergistic'] == False] # exclude synergistic mutations
    else:
        subset_df = final_df.loc[final_df['synergistic'] == True]

    strong_subset, moderate_subset, weak_subset = [], [], []
    for model in models_for_plot:
        if model == 'B62 rank':
            strong = sum([int(x) <= 3 for x in subset_df[model].values])
            moderate = sum([int(x) <= 6 for x in subset_df[model].values])
            strong_subset.append(strong)
            moderate_subset.append(moderate)
            weak_subset.append(moderate) # dummy
        else:
            strong_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) and int(x.split(r" $\rightarrow$ ")[1]) <= 3 for x in subset_df[model].values]))
            moderate_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) and int(x.split(r" $\rightarrow$ ")[1]) <= 6 for x in subset_df[model].values]))
            weak_subset.append(sum([int(x.split(r" $\rightarrow$ ")[1]) < int(x.split(r" $\rightarrow$ ")[0]) for x in subset_df[model].values]))

    max_mt_rank_to_xs = {
        3: np.array(strong_subset),
        6: np.array(moderate_subset),
        20: np.array(weak_subset),
    }

    n = len(subset_df)


    significance_arrays_subset = []
    pvs_corrected_arrays_subset = []
    for max_mt_rank, xs in max_mt_rank_to_xs.items():
        # print(f'max mt rank: {max_mt_rank}')

        p = get_p(max_mt_rank)
        pvs = [get_binom_pvalue(x, n, p) for x in xs]

        # # get p-values by shuffling ranks
        # get_pvalue_from_shuffling(wt_ranks_list[0], mt_ranks_list[0], "strong")

        # Holm–Bonferroni correction
        _, pvs_corrected, _, _ = multipletests(pvs, alpha=0.05, method="holm")

        # print(pvs_corrected)

        is_significant = pvs_corrected <= 0.05

        significance_arrays_subset.append(is_significant)
        pvs_corrected_arrays_subset.append(pvs_corrected)

    # save p-values to tsv
    pvals_df_dict = {'model': models_for_plot}
    for i, max_mt_rank in enumerate(max_mt_rank_to_xs.keys()):
        pvals_df_dict[f'p_value_corrected_max_mt_rank_{max_mt_rank}'] = pvs_corrected_arrays_subset[i].tolist()
    pvals_df = pd.DataFrame(pvals_df_dict)
    pvals_df.to_csv(f'antigen_table_pvalues_against_random_for_subset_{subset_name}{normalize_by_average_prediction__str}.tsv', sep='\t', index=False)


    ## now compute p-value of each model against blosum62
    blosum62_strong = strong_subset[0]
    blosum62_moderate = moderate_subset[0]

    significance_arrays_vs_blosum62 = []
    pvs_corrected_arrays_vs_blosum62 = []
    for i, (max_mt_rank, xs) in enumerate(max_mt_rank_to_xs.items()):
        if max_mt_rank == 20:
            continue # skip weak
        print(f'max mt rank vs blosum62: {max_mt_rank}')

        pvs_vs_blosum62 = []
        for x in xs:
            # compute p-value of getting at least x successes when the null hypothesis is that the success probability is that of blosum62
            if max_mt_rank == 3:
                p_blosum62 = blosum62_strong / n
            elif max_mt_rank == 6:
                p_blosum62 = blosum62_moderate / n

            pvs_vs_blosum62.append(get_binom_pvalue(x, n, p_blosum62))

        # Holm–Bonferroni correction
        _, pvs_corrected_vs_blosum62, _, _ = multipletests(pvs_vs_blosum62, alpha=0.05, method="holm")

        print(pvs_corrected_vs_blosum62)

        is_significant_vs_blosum62 = pvs_corrected_vs_blosum62 <= 0.05

        significance_arrays_vs_blosum62.append(is_significant_vs_blosum62)
        pvs_corrected_arrays_vs_blosum62.append(pvs_corrected_vs_blosum62)

    # save p-values to tsv
    pvals_df_dict = {'model': models_for_plot}
    for i, max_mt_rank in enumerate(max_mt_rank_to_xs.keys()):
        if max_mt_rank == 20:
            continue # skip weak
        pvals_df_dict[f'p_value_corrected_max_mt_rank_{max_mt_rank}'] = pvs_corrected_arrays_vs_blosum62[i].tolist()
    pvals_df = pd.DataFrame(pvals_df_dict)
    pvals_df.to_csv(f'antigen_table_pvalues_against_blosum62_for_subset_{subset_name}{normalize_by_average_prediction__str}.tsv', sep='\t', index=False)


    fontsize = 16
        
    bars = ax.bar(models_for_plot, strong_subset, color=colors, hatch='//', label='strongly suggested')
    # add annotations
    for i, bar in enumerate(bars):
        height = bar.get_height()
        x = bar.get_x() + bar.get_width() / 2
        if significance_arrays_subset[0][i]:
            ax.text(
                x,               # centered horizontally
                height + 0.00,   # a little above the bar
                "*", # f"{int(width)} / {num_mutations}",
                va='bottom',
                ha='right',
                fontsize=fontsize+1
            )
        if significance_arrays_vs_blosum62[0][i]:
            ax.text(
                x,               # centered horizontally
                height + 0.00,   # a little above the bar
                "#", # f"{int(width)} / {num_mutations}",
                va='bottom',
                ha='left',
                fontsize=fontsize+1
            )

    moderate_successes_minus_strong_subset = np.array(moderate_subset) - np.array(strong_subset)
    bars = ax.bar(models_for_plot, moderate_successes_minus_strong_subset, bottom=strong_subset, color=colors, hatch='..', label='moderately suggested')
    # add annotations
    for i, bar in enumerate(bars):
        height = bar.get_height() + strong_subset[i]
        x = bar.get_x() + bar.get_width() / 2 
        if significance_arrays_subset[1][i]:
            ax.text(
                x,               # centered horizontally
                height + 0.00,   # a little above the bar
                "*", # f"{int(width)} / {num_mutations}",
                va='bottom',
                ha='right',
                fontsize=fontsize+1
            )
        if significance_arrays_vs_blosum62[1][i]:
            ax.text(
                x,               # centered horizontally
                height + 0.00,   # a little above the bar
                "#", # f"{int(width)} / {num_mutations}",
                va='bottom',
                ha='left',
                fontsize=fontsize+1
            )

    # --- Weakly suggested bars stacked on top ---
    weak_successes_minus_strong_and_moderate = np.array(weak_subset) - np.array(moderate_subset)
    bars = ax.bar(
        models_for_plot,
        weak_successes_minus_strong_and_moderate,
        bottom=np.array(moderate_subset),
        color=colors,
        hatch='',
        label='weakly suggested'
    )

    # add annotations for weak bars
    for i, bar in enumerate(bars):
        height = bar.get_height() + moderate_subset[i]
        x = bar.get_x() + bar.get_width() / 2 
        if significance_arrays_subset[2][i]:
            ax.text(
                x,               # centered horizontally
                height + 0.00,   # a little above the bar
                "*", # f"{int(width)} / {num_mutations}",
                va='bottom',
                ha='right',
                fontsize=fontsize+1
            )

    ax.grid(axis='y', ls='--')
    ax.set_ylim(0, n)
    ax.set_xticks([])
    ax.tick_params(axis='y', labelsize=fontsize+1)
    if show_ylabel: ax.set_ylabel('number of correctly suggested\nstabilizing mutations', fontsize=fontsize+3)
    ax.set_title(subset_name, fontsize=fontsize+5)

subsets = ['proline', 'cavity-filling', 'electrostatic', 'synergistic']
ncols = len(subsets)
nrows = 1
colsize = 3.2
rowsize = 4.5
fig, axs = plt.subplots(figsize=(ncols*colsize, nrows*rowsize), ncols=ncols, nrows=nrows)
for i, (ax, subset_name) in enumerate(zip(axs, subsets)):
    barplot_subset_of_mutations_in_ax(final_df, subset_name, ax, show_ylabel=i==0)
plt.tight_layout()
os.makedirs('plots', exist_ok=True)
plt.savefig(f'plots/summary_all_subsets{normalize_by_average_prediction__str}.png')
plt.savefig(f'plots/summary_all_subsets{normalize_by_average_prediction__str}.pdf')
plt.close()

## legend of models
legend_handles = [
    Patch(facecolor=MODEL_TO_COLOR[model], edgecolor=MODEL_TO_COLOR[model], label=MODEL_TO_PRETTY_NAME[model])
    for model in models_for_plot
]
fig, ax = plt.subplots(figsize=(15, 2))
ax.legend(handles=legend_handles, loc='center', ncols=4, fontsize=16)
ax.axis('off')   # hide axes to show only legend
plt.savefig(f'plots/summary_all_subsets__models_legend.png')
plt.savefig(f'plots/summary_all_subsets__models_legend.pdf')
plt.close()



## make the latex table!!!

import pandas as pd
from textwrap import dedent

# === INPUT / OUTPUT ===
csv_path = f"antigen_table{normalize_by_average_prediction__str}.csv"
out_path = f"antigen_table{normalize_by_average_prediction__str}.tex"

# === LOAD CSV ===
df = pd.read_csv(csv_path).fillna("")

# Separate summary rows (rows where antigen name is empty)
summary_df = df[df["antigen name"] == ""].copy()
df = df[df["antigen name"] != ""].copy()

# === COLUMN ORDER ===
methods = [ ## MUST match the content and order of `models` exactly
    ("rosetta", r"\makecell{Rosetta}"),
    ("proteinmpnn_v_48_030", r"\makecell{Protein\\MPNN\\0.30}"),
    ("thermompnn", r"\makecell{Thermo\\MPNN\\+ Megascale}"),
    ("hermes_py_050", r"\makecell{HERMES\\-{\em fixed} 0.50}"),
    ("hermes_py_050_ft_casp12_perc0p5_relaxed_pred", r"\makecell{HERMES\\-{\em FT\_relaxed}\\0.50}"),
    ("hermes_py_050_ft_cdna117k_ddg_st", r"\makecell{HERMES\\-{\em fixed} 0.50\\+ cDNA117k}"),
    ("hermes_py_050_ft_mega_thermompnn_ddg_st", r"\makecell{HERMES\\-{\em fixed} 0.50\\+ Megascale}")
]

antigen_name_to_pretty_name = {
    'rsv_f': r'RSV-F\\4JHW',
    'ha': r'HA\\7VDF',
    'hmpv_f': r'hMPV-F\\5WB0',
    'denv_e': r'DENV-E\\1OAN',
    'sars_cov_2': r'SARS-Cov-2\\6VSB',
}

mutant_name_to_pretty_name = {
    'Cav1': r'Cav1 \citep{mclellan_structure-based_2013}',
    'Prol': r'Uncl. \citep{lee_rational_2024}',
    'Uncleaved Prefusion-Closed': r'Uncl. \citep{lee_rational_2024}',
    'TriC': r'TriC \citep{mclellan_structure-based_2013}',
    'Universal-HA': r'Universal-HA \citep{milder_universal_2022}',
    'M104': r'M104 \citep{gonzalez_general_2024}',
    'MPV-2cREKR': r'MPV-2cREKR \citep{bakkers_efficacious_2024}',
    'SC12': r'SC12 \citep{phan_conserved_2022}',
    'hexapro': r'hexapro \citep{hsieh_structure-based_2020}',
}

# === HEADER (built piecewise for clarity and correctness) ===
header_top = dedent(r"""
\begin{table}[t]
    \centering
    \resizebox{\textwidth}{!}{
        \begin{tabular}{c c c c | c c c c c c c}
            \toprule
            \multirow{2}{*}{\makecell{antigen\\PDB id}} &
            \multirow{2}{*}{\makecell{stabilized\\name}} &
            \multirow{2}{*}{mutation} &
            \multirow{2}{*}{\makecell{BLOSUM62\\score ; rank}} &
""")[1:]  # keep content but drop leading newline to align with later concatenation

# method header line
method_headers = "                " + " & ".join([m[1] for m in methods]) + r" \\"

# second header line with cmidrule and r_mt - r_wt
second_header = (
    "\n                \\cmidrule(lr){5-11}\n"
    "                & & & & "
    + " & ".join([r"$r_\wt \rightarrow r_\mt$"] * len(methods))
    + r" \\"
    + "\n                \\midrule\n"
)

latex = header_top + method_headers + second_header

# === BODY ===
# Group by antigen name, preserving original order if possible
for antigen, df_ag in df.groupby("antigen name", sort=False):
    n_ag = len(df_ag)
    ag_written = False  # flag to write multirow antigen only once

    # within antigen, group by stabilized name
    i_row = 0
    for stab, df_stab in df_ag.groupby("stabilized name", sort=False):
        n_stab = len(df_stab)
        stab_written = False  # write multirow stabilized name only once

        for _, row in df_stab.iterrows():
            # antigen column (multirow only on the first row for that antigen)
            ag_col = ""
            if not ag_written:
                # produce the multirow cell for antigen (escape underscores)
                ag_text = antigen_name_to_pretty_name[str(antigen)]
                ag_col = rf"\multirow{{{n_ag}}}{{*}}{{\makecell{{{ag_text}}}}}"

            # stabilized column (multirow only on the first row for that stabilized name)
            stab_col = ""
            if not stab_written:
                stab_text = mutant_name_to_pretty_name[str(row["stabilized name"])]
                # If stab_text is long you may want \makecell, but keep as-is here
                stab_col = rf"\multirow{{{n_stab}}}{{*}}{{{stab_text}}}"

            mut = str(row.get("mutation", "")).replace("_", r"\_")
            b62 = str(row.get("B62 score", ""))

            vals = []
            for key, _label in methods:
                v = row.get(key, "")

                v_str = str(v).strip() if pd.notna(v) else ""

                # add color annotation
                wt_rank = int(v_str.split(r" $\rightarrow$ ")[0])
                mt_rank = int(v_str.split(r" $\rightarrow$ ")[1])

                if mt_rank <= 3 and mt_rank > wt_rank:
                    v_str = r"\yellowl " + v_str
                elif mt_rank <= 3 and mt_rank < wt_rank:
                    v_str = r"\green " + v_str
                elif mt_rank <= 6 and mt_rank > 3 and mt_rank < wt_rank:
                    v_str = r"\greenl " + v_str
                
                vals.append(v_str if v_str != "" else "-")

            # Build the row. Empty antigen/stabilized multirow columns are represented as empty strings.
            latex += (
                "            "
                + f"{ag_col if ag_col else ''} & {stab_col if stab_col else ''} & {mut} & {b62} & "
                + " & ".join(vals)
                + r" \\"
                + "\n"
            )

            # after writing the first row for antigen/stabilized, mark flags True
            ag_written = True
            stab_written = True

        # add cmidrule between stabilized groups within the same antigen
        if i_row != len(df_ag.groupby("stabilized name", sort=False)) - 1:
            latex += "            \\cmidrule(lr){2-11}\n"
        
        i_row += 1

    # after finishing all stabilized groups in this antigen, draw a midrule
    latex += "            \\midrule\n"

# === SUMMARY ROWS ===
# We expect summary_df to contain rows like the "at least strong/moderate/weak" lines.
if not summary_df.empty:
    color_str = ["\green ", "\greenl ", ""]
    i_row = 0
    for idx, row in summary_df.iterrows():
        # prefer "mutation" column for the label, else stabilized name; fallback to empty
        label = str(row.get("B62 score")).replace("_", r"\_")

        # Build the summary line:
        #  & & \multicolumn{2}{c|}{\makecell{proportion of\\<label> suggested mutations}} & <vals...> \\
        left = "            & \\multicolumn{3}{c|}{" + color_str[i_row] + "\\makecell{proportion of correctly and\\\\" + label + r" suggested mutations}} & "

        vals = []
        for i_method, (key, _label) in enumerate(methods): # significance_arrays
            v = row.get(key, "")
            v_str = str(v).strip() if pd.notna(v) else ""

            # bold if p-value is significant
            vals.append(rf"\textbf{{{v_str}}}" if significance_arrays[i_row][i_method] else v_str)

        latex += left + " & ".join(vals) + r" \\" + "\n"
        # keep the cmidrule consistent with example (after each summary line)
        if i_row != len(summary_df) - 1:
            latex += "            \\cmidrule(lr){2-11}\n"
        
        i_row += 1


# === FOOTER ===
footer = dedent(r"""
            \bottomrule
        \end{tabular}
    }
    \caption{Your descriptive caption here.}
    \label{tab:example}
\end{table}
""")
latex += footer

# annotate with colors
latex = annotate_table(latex)

# === WRITE OUTPUT ===
with open(out_path, "w") as f:
    f.write(latex)

print(f"LaTeX table written to {out_path}")




## mutation types latex table

out_path = 'antigen_table_mutation_types.tex'

# === HEADER (built piecewise for clarity and correctness) ===
header_top = dedent(r"""
\begin{table}[t]
    \centering
    \resizebox{\textwidth}{!}{
        \begin{tabular}{c c c | c c c}
            \toprule
            \makecell{antigen\\PDB id} &
            \makecell{stabilized\\name} &
            \makecell{mutation} &
            \makecell{mutation\\type} &
            \makecell{is synergistic} &
            \makecell{notes} \\
""")[1:]  # keep content but drop leading newline to align with later concatenation

latex = header_top + "\n                \\midrule\n"

# === BODY ===
# Group by antigen name, preserving original order if possible
for i_ag, (antigen, df_ag) in enumerate(df.groupby("antigen name", sort=False)):
    n_ag = len(df_ag)
    ag_written = False  # flag to write multirow antigen only once

    # within antigen, group by stabilized name
    i_row = 0
    for stab, df_stab in df_ag.groupby("stabilized name", sort=False):
        n_stab = len(df_stab)
        stab_written = False  # write multirow stabilized name only once

        for _, row in df_stab.iterrows():
            # antigen column (multirow only on the first row for that antigen)
            ag_col = ""
            if not ag_written:
                # produce the multirow cell for antigen (escape underscores)
                ag_text = antigen_name_to_pretty_name[str(antigen)]
                ag_col = rf"\multirow{{{n_ag}}}{{*}}{{\makecell{{{ag_text}}}}}"

            # stabilized column (multirow only on the first row for that stabilized name)
            stab_col = ""
            if not stab_written:
                stab_text = mutant_name_to_pretty_name[str(row["stabilized name"])]
                # If stab_text is long you may want \makecell, but keep as-is here
                stab_col = rf"\multirow{{{n_stab}}}{{*}}{{{stab_text}}}"

            mut = str(row.get("mutation", "")).replace("_", r"\_")
            mut_type = str(row.get("mutation type", "")).replace("_", r"\_")
            is_synergistic = str(row.get("synergistic", "")).replace("_", r"\_")
            notes = str(row.get("notes", "")).replace("_", r"\_")
            

            # Build the row. Empty antigen/stabilized multirow columns are represented as empty strings.
            latex += (
                "            "
                + f"{ag_col if ag_col else ''} & {stab_col if stab_col else ''} & {mut} & {mut_type} & {is_synergistic} & {notes} "
                + r" \\"
                + "\n"
            )

            # after writing the first row for antigen/stabilized, mark flags True
            ag_written = True
            stab_written = True

        # add cmidrule between stabilized groups within the same antigen
        if i_row != len(df_ag.groupby("stabilized name", sort=False)) - 1:
            latex += "            \\cmidrule(lr){2-6}\n"
        
        i_row += 1

    # after finishing all stabilized groups in this antigen, draw a midrule
    if i_ag != len(df.groupby("antigen name", sort=False))-1:
        latex += "            \\midrule\n"


# === FOOTER ===
footer = dedent(r"""
            \bottomrule
        \end{tabular}
    }
    \caption{Your descriptive caption here.}
    \label{tab:example}
\end{table}
""")
latex += footer

# annotate with colors
latex = annotate_table(latex)

# === WRITE OUTPUT ===
with open(out_path, "w") as f:
    f.write(latex)

print(f"Mutation types LaTeX table written to {out_path}")



