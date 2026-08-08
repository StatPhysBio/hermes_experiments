
hermes_dir='/gscratch/stf/gvisan01/hermes/'

# model_version_list='hermes_py_000 hermes_py_000_ft_cdna117k_relaxed_pred hermes_py_000_ft_cdna117k_ddg_st hermes_py_000_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st hermes_py_050 hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_cdna117k_relaxed_pred hermes_py_050_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st'
# model_version_list='hermes_py_000_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st hermes_py_050_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st'
# model_version_list='hermes_py_050_ft_casp12_perc0p5_relaxed_pred'

# model_version_list='hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st'
model_version_list='hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st'
# model_version_list='hermes_py_050_untrained_ft_mega_thermompnn_ddg_st'

model_idx_list='0 1 2 3 4 5 6 7 8 9'

parallelism=0

results_dir='./results_all_sites/'
mkdir -p $results_dir

for model_version in $model_version_list
    do

    for model_idx in $model_idx_list
        do

        echo $model_version $model_idx

        python -u $hermes_dir'run_hermes_on_pdbfiles.py' \
                        -m $model_version \
                        -r logits \
                        -pd ./pdbs \
                        -o $results_dir$model_version'-model_idx='$model_idx'.csv' \
                        -pp $parallelism \
                        --model_idxs $model_idx
        
        python -u keep_only_desired_mutations.py \
                        -m $model_version'-model_idx='$model_idx \
                        -p 0

        python -u keep_only_desired_mutations.py \
                        -m $model_version'-model_idx='$model_idx \
                        -p 1
    done

done