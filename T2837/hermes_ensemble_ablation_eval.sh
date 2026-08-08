

model_version_list='hermes_py_050' # hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_mega_thermompnn_ddg_st'

for model_version in $model_version_list
    do

    echo $model_version

    python -u correlations_ensemble_ablation.py \
                --model_version $model_version \
                --system_name T2837


done

