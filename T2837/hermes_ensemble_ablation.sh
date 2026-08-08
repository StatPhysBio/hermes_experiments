


model_version_list='hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_mega_thermompnn_ddg_st'

ensemble_size_list='1 2 3 4 5 6 7 8 9'

num_repeats=20

use_mt_structure='0'

base_dir='./'
output_dir=$base_dir'results_ensemble_ablation/'

for model_version in $model_version_list
    do

    echo $model_version

    for ensemble_size in $ensemble_size_list
        do

        echo $ensemble_size

        for ((repeat=0; repeat<num_repeats; repeat++))
            do

            echo $repeat

            python -u /gscratch/stf/gvisan01/hermes/mutation_effect_prediction_with_hermes.py \
                                --model_version $model_version \
                                --csv_file $base_dir'T2837_ddg_experimental.csv' \
                                --folder_with_pdbs /gscratch/stf/gvisan01/hermes_inference/experiments__all/T2837/pdbs/ \
                                --output_dir $output_dir \
                                --wt_pdb_column pdbid \
                                --mutant_column variant \
                                --mutant_chain_column chainid \
                                --mutant_split_symbol"=|" \
                                --use_mt_structure $use_mt_structure \
                                --ensemble_size $ensemble_size
            
            output_filepath=$output_dir$model_version'/T2837_ddg_experimental-'$model_version'-use_mt_structure='$use_mt_structure'.csv'
            new_output_filepath=$output_dir$model_version'/T2837_ddg_experimental-'$model_version'-use_mt_structure='$use_mt_structure'-ensemble_size='$ensemble_size'-repeat='$repeat'.csv'
            mv "$output_filepath" "$new_output_filepath"
            
        done

    done

done

