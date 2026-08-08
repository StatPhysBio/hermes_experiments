
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REFERENCE_MATRIX_TYPE = 'mean_of_abs_symmetric'
OUT_DIR = 'spearman_ratio_vs_mean_of_abs'


def load_offdiag_values(csv_path):
    '''Load a 20x20 amino-acid matrix and return its upper-triangle (off-diagonal)
    entries as a flat array, preserving cell order so two matrices align.'''
    mat = pd.read_csv(csv_path, index_col=0).values
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


if __name__ == '__main__':

    # discover the ratio matrix directories and sort them by percentile k
    ratio_dirs = glob.glob('ratio_of_abs_below_*_symmetric')
    ratio_dirs = sorted(ratio_dirs, key=lambda d: int(d.split('_')[4]))

    # strata are the subdirectories shared by every ratio matrix type (all, core, ...)
    strata = sorted(os.path.basename(os.path.dirname(p))
                    for p in glob.glob(os.path.join(ratio_dirs[0], '*', 'matrices')))

    os.makedirs(OUT_DIR, exist_ok=True)

    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', None)

    for stratum in strata:

        results = {}  # results[model][k] = spearman r

        for ratio_dir in ratio_dirs:

            k = int(ratio_dir.split('_')[4])
            matrices_dir = os.path.join(ratio_dir, stratum, 'matrices')
            ref_dir = os.path.join(REFERENCE_MATRIX_TYPE, stratum, 'matrices')

            for csv_path in sorted(glob.glob(os.path.join(matrices_dir, '*.csv'))):

                model_version = os.path.splitext(os.path.basename(csv_path))[0]

                ref_path = os.path.join(ref_dir, f'{model_version}.csv')
                if not os.path.exists(ref_path):
                    print(f'  [skip] {stratum}: no reference matrix for {model_version} in {ref_dir}')
                    continue

                ratio_vals = load_offdiag_values(csv_path)
                ref_vals = load_offdiag_values(ref_path)

                # only correlate cells that are defined in both matrices
                valid = np.isfinite(ratio_vals) & np.isfinite(ref_vals)
                r, _ = spearmanr(ratio_vals[valid], ref_vals[valid])

                results.setdefault(model_version, {})[k] = r

        # assemble into a table: rows = model, columns = percentile k
        table = pd.DataFrame(results).T
        table = table.reindex(sorted(table.columns), axis=1)
        table.columns = [f'k={c}' for c in table.columns]

        print(f'\n[{stratum}] Spearman correlation of each ratio_of_abs_below_k_symmetric matrix')
        print(f'vs. the same model\'s {REFERENCE_MATRIX_TYPE}/{stratum} matrix (off-diagonal cells):\n')
        print(table.round(4))

        out_path = os.path.join(OUT_DIR, f'{stratum}.csv')
        table.to_csv(out_path)
        print(f'Saved to {out_path}')
