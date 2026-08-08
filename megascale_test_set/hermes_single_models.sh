


model_version_list='hermes_py_000 hermes_py_050 hermes_py_000_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_000_ft_mega_thermompnn_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st' # 'hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_mega_thermompnn_ddg_st'

model_idx_list='0' # 1 2 3 4 5 6 7 8 9'

use_mt_structure='0'

base_dir='./'
output_dir=$base_dir'results_single_models/'

mkdir -p "$output_dir"

for model_version in $model_version_list
    do

    echo $model_version

    for model_idx in $model_idx_list
        do

        echo $model_idx


        python -u /gscratch/stf/gvisan01/hermes/mutation_effect_prediction_with_hermes.py \
                        --model_version $model_version \
                        --csv_file $base_dir'test_targets.csv' \
                        --folder_with_pdbs /gscratch/stf/gvisan01/hermes_inference/training_data/finetuning/mega_thermompnn_neg/pdbs \
                        --output_dir $output_dir \
                        --wt_pdb_column pdbid \
                        --mutant_column variant \
                        --mutant_chain_column chainid \
                        --mutant_split_symbol"=|" \
                        --use_mt_structure $use_mt_structure \
                        --model_idxs $model_idx

        output_filepath=$output_dir$model_version'/test_targets-'$model_version'-use_mt_structure='$use_mt_structure'.csv'
        new_output_filepath=$output_dir$model_version'/test_targets-'$model_version'-use_mt_structure='$use_mt_structure'-model_idx='$model_idx'.csv'
        mv "$output_filepath" "$new_output_filepath"
    
    done

done

