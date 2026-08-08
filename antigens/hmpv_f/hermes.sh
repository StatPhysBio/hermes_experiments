
hermes_dir='/gscratch/stf/gvisan01/hermes/'

# model_version_list='hermes_py_000 hermes_py_000_ft_cdna117k_relaxed_pred hermes_py_000_ft_cdna117k_ddg_st hermes_py_000_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st hermes_py_050 hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_cdna117k_relaxed_pred hermes_py_050_ft_cdna117k_relaxed_pred_ft_cdna117k_ddg_st'
# model_version_list='hermes_py_000_ft_mega_thermompnn_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st hermes_py_000_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st hermes_py_050_ft_cdna117k_relaxed_pred_ft_mega_thermompnn_ddg_st'

# model_version_list='hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_mega_thermompnn_ddg_st'
model_version_list='hermes_py_050_untrained_ft_mega_thermompnn_ddg_st'

parallelism=0

results_dir='./results_all_sites/'
mkdir -p $results_dir

for model_version in $model_version_list
    do

    echo $model_version

    python -u $hermes_dir'run_hermes_on_pdbfiles.py' \
                    -m $model_version \
                    -r logits \
                    -pd ./pdbs \
                    -o $results_dir$model_version'.csv' \
                    -pp $parallelism
    
    python -u keep_only_desired_mutations.py \
                    -m $model_version \
                    -p 0
    
    python -u keep_only_desired_mutations.py \
                    -m $model_version \
                    -p 1

done
