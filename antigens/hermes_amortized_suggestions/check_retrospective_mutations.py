
import os
import numpy as np
import pandas as pd


ANTIGENS = ['rsv_f', 'denv_e']
PIPELINES = ['stabilize_prefusion', 'stab_pre_destab_post']
MODELS = ['hermes_py_050_ft_casp12_perc0p5_relaxed_pred', 'proteinmpnn_v_48_030']

if __name__ == "__main__":

    for antigen in ANTIGENS:

        retrospective_mutations = pd.read_csv(f'../{antigen}/mutations.csv')['mutation'].values

        for pipeline in PIPELINES:

            for model in MODELS:

                ranked_mutations = pd.read_csv(f'{antigen}/suggested_mutations__{antigen}__{model}__{pipeline}__max_per_site_3.csv')['mutation'].values

                # rank the retrospective mutations, assign nan if not found
                ranks = []
                for mutation in retrospective_mutations:
                    if mutation in ranked_mutations:
                        ranks.append(np.where(ranked_mutations == mutation)[0][0] + 1)  # +1 for 1-based rank
                    else:
                        ranks.append(np.nan)
                print(f'{antigen} - {pipeline} - {model}:')
                for mutation, rank in zip(retrospective_mutations, ranks):
                    print(f'  {mutation}: rank {rank}')
                print()
