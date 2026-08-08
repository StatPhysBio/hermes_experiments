

model_version_list='hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_cdna117k_ddg_st' # 'hermes_py_050 hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_mega_thermompnn_ddg_st'

for model_version in $model_version_list
    do

    echo $model_version

    python -u correlations_single_models.py \
                --model_version $model_version

done

