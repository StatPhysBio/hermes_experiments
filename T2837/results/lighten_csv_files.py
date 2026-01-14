
import os
import pandas as pd

model_dirs = [path for path in os.listdir('./') if os.path.isdir(path)]

columns_to_keep = ['dataset', 'score', 'pdbid', 'chainid', 'position', 'variant', 'score']
columns_to_keep += ['neg_ddg_pred', 'pe_mt__minus__pe_wt', 'log_proba_mt__minus__log_proba_wt', 'log_p_mt__minus__log_p_wt']

for model_dir in model_dirs:

    # find csv file
    csv_file = [f for f in os.listdir(model_dir) if f.endswith('.csv') and f.startswith('T2837_ddg_experimental')]
    assert len(csv_file) == 1, f"Expected exactly one CSV file in {model_dir}, found {len(csv_file)}"
    csv_file = csv_file[0]

    df = pd.read_csv(os.path.join(model_dir, csv_file))

    # keep only columns_to_keep, but don't throw error if column doesn't exist
    df = df[[col for col in columns_to_keep if col in df.columns]]
    df.to_csv(os.path.join(model_dir, csv_file), index=False)



