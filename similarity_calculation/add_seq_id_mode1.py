

import pandas as pd

for csvfile in ['megascale_on_casp12__highest_sim_hits.csv',
                'megascale_on_distillation__highest_sim_hits.csv',
                'megascale_on_proteinmpnn__highest_sim_hits.csv',
                't2837_on_casp12__highest_sim_hits.csv',
                't2837_on_distillation__highest_sim_hits.csv',
                't2837_on_proteinmpnn__highest_sim_hits.csv']:

    df = pd.read_csv(csvfile)
    df['seq_id_mode1'] = df['pident'] * (df['length'] / df[["qlen", "slen"]].min(axis=1))
    df.to_csv(csvfile, index=False)

