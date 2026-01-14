
import os
import pandas as pd


columns_to_keep = ['PDB_filename', 'mutant_chain', 'mutant', 'Mutation(s)_cleaned', '#Pdb']
columns_to_keep += ['neg_ddg_pred', 'pe_mt__minus__pe_wt', 'log_proba_mt__minus__log_proba_wt', 'log_p_mt__minus__log_p_wt']

for split in ['easy', 'medium', 'hard']:
    for fold in ['fold1', 'fold2', 'fold3']:

        model_dirs = [path for path in os.listdir(f'/gscratch/stf/gvisan01/hermes_inference/experiments/skempi/supervised_models/{split}/{fold}/results/')]

        for adir in model_dirs:

            model_dir = os.path.join(f'/gscratch/stf/gvisan01/hermes_inference/experiments/skempi/supervised_models/{split}/{fold}/results', adir)
            # find csv file
            csv_file = [f for f in os.listdir(model_dir) if f.endswith('.csv') and f.startswith('test_targets')]
            assert len(csv_file) == 1, f"Expected exactly one CSV file in {model_dir}, found {len(csv_file)}"
            csv_file = csv_file[0]

            df = pd.read_csv(os.path.join(model_dir, csv_file))

            # keep only columns_to_keep, but don't throw error if column doesn't exist
            df = df[[col for col in columns_to_keep if col in df.columns]]
            df.to_csv(os.path.join(model_dir, csv_file), index=False)

