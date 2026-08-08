


model_version_list='hermes_py_000' # 'hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_mega_thermompnn_ddg_st'

ensemble_size_list='1 10' # 2 3 4 5 6 7 8 9'

num_repeats=11

use_mt_structure='0'

base_dir='./'
output_dir=$base_dir'results_ensemble_ablation/'

mkdir -p "$output_dir"
timing_csv=$output_dir'timing_profile.csv'
echo 'model_version,ensemble_size,repeat,time (s)' > "$timing_csv"

for model_version in $model_version_list
    do

    echo $model_version

    for ensemble_size in $ensemble_size_list
        do

        echo $ensemble_size

        for ((repeat=0; repeat<num_repeats; repeat++))
            do

            echo $repeat

            start_time=$(date +%s.%N)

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
                            --ensemble_size $ensemble_size

            end_time=$(date +%s.%N)
            elapsed=$(echo "$end_time - $start_time" | bc)
            echo "$model_version,$ensemble_size,$repeat,$elapsed" >> "$timing_csv"

            output_filepath=$output_dir$model_version'/test_targets-'$model_version'-use_mt_structure='$use_mt_structure'.csv'
            new_output_filepath=$output_dir$model_version'/test_targets-'$model_version'-use_mt_structure='$use_mt_structure'-ensemble_size='$ensemble_size'-repeat='$repeat'.csv'
            mv "$output_filepath" "$new_output_filepath"
            
        done

    done

done

