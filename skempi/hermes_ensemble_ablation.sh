


model_version_list='hermes_py_000 hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred'

ensemble_size_list='1 3 6 9' # 2 3 4 5 6 7 8 9'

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
                            --csv_file $base_dir'skempi_v2_cleaned_NO_1KBH.csv' \
                            --folder_with_pdbs /gscratch/stf/gvisan01/hermes_inference/experiments__all/skempi/pdbs \
                            --output_dir $output_dir \
                            --wt_pdb_column PDB_filename \
                            --mutant_column mutant \
                            --mutant_chain_column mutant_chain \
                            --mutant_split_symbol"=|" \
                            --use_mt_structure $use_mt_structure \
                            --ensemble_size $ensemble_size
            
            output_filepath=$output_dir$model_version'/skempi_v2_cleaned_NO_1KBH-'$model_version'-use_mt_structure='$use_mt_structure'.csv'
            new_output_filepath=$output_dir$model_version'/skempi_v2_cleaned_NO_1KBH-'$model_version'-use_mt_structure='$use_mt_structure'-ensemble_size='$ensemble_size'-repeat='$repeat'.csv'
            mv "$output_filepath" "$new_output_filepath"
            
        done

    done

done

