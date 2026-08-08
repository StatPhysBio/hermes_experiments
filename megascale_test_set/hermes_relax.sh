

model_version_list='hermes_py_000 hermes_py_050' # 'hermes_py_050 hermes_py_000'


base_dir='./'
relaxed_version='relaxed_nrep1_ens1_nowt_side12_bb0'
output_dir=$base_dir'results_'$relaxed_version

for model_version in $model_version_list
    do

    echo $model_version

    # python -u ../../concat_split_dfs.py \
    #                     --model_version $model_version \
    #                     --csv_file $base_dir'test_targets.csv' \
    #                     --output_dir $output_dir \
    
    # python correlations.py \
    #         --model_version $model_version'__'$relaxed_version

    # python correlations_stratified.py \
    #         --model_version $model_version'__'$relaxed_version

    python correlations_stratified_by_similarity_to_training.py \
            --model_version $model_version'__'$relaxed_version

    python -u correlations_stratified_by_similarity_to_training__bootstraps.py \
                --model_version $model_version'__'$relaxed_version \
                --n_bootstraps 1000

done

