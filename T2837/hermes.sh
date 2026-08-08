

# model_version_list='hermes_bp_000 hermes_bp_000_ft_cdna117k_ddg_st hermes_bp_000_ft_ros_ddg_st hermes_bp_050 hermes_bp_050_ft_cdna117k_ddg_st hermes_bp_050_ft_ros_ddg_st hermes_py_000 hermes_py_000_ft_cdna117k_ddg_st hermes_py_000_ft_ros_ddg_st hermes_py_000_untrained_ft_cdna117k_ddg_st hermes_py_050 hermes_py_050_ft_cdna117k_ddg_st hermes_py_050_ft_ros_ddg_st hermes_py_050_untrained_ft_cdna117k_ddg_st hermes_py_000_ft_esmfold_cdna117k_ddg_st hermes_py_050_ft_esmfold_cdna117k_ddg_st hermes_bp_000_ft_esmfold_cdna117k_ddg_st hermes_bp_050_ft_esmfold_cdna117k_ddg_st'
# model_version_list='hermes_py_000 hermes_py_050 hermes_py_000_ft_cdna117k_relaxed_pred hermes_py_050_ft_cdna117k_relaxed_pred hermes_py_000_ft_cdna117k_ddg_st hermes_py_050_ft_cdna117k_ddg_st'
# model_version_list='hermes_py_000_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_casp12_perc0p5_relaxed_pred'
# model_version_list='hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st'

model_version_list='hermes_py_000 hermes_py_050 hermes_py_000_ft_casp12_perc0p5_relaxed_pred hermes_py_050_ft_casp12_perc0p5_relaxed_pred hermes_py_000_ft_cdna117k_ddg_st hermes_py_050_ft_cdna117k_ddg_st hermes_py_000_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st hermes_py_050_ft_casp12_perc0p5_relaxed_pred_ft_cdna117k_ddg_st hermes_py_000_untrained_ft_cdna117k_ddg_st hermes_py_050_untrained_ft_cdna117k_ddg_st'

use_mt_structure='0'

base_dir='/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/T2837'
output_dir=$base_dir'results/'

for model_version in $model_version_list
    do

    echo $model_version

    # python -u /gscratch/stf/gvisan01/hermes/mutation_effect_prediction_with_hermes.py \
    #                     --model_version $model_version \
    #                     --csv_file $base_dir'T2837_ddg_experimental.csv' \
    #                     --folder_with_pdbs /gscratch/stf/gvisan01/hermes_inference/hermes_experiments/T2837/pdbs/ \
    #                     --output_dir $output_dir \
    #                     --wt_pdb_column pdbid \
    #                     --mutant_column variant \
    #                     --mutant_chain_column chainid \
    #                     --mutant_split_symbol"=|" \
    #                     --use_mt_structure $use_mt_structure
                        
    # python -u correlations.py \
    #                     --model_version $model_version \
    #                     --use_mt_structure $use_mt_structure \
    #                     --system_name T2837

    # python -u correlations__with_percentiles.py \
    #                     --model_version $model_version \
    #                     --use_mt_structure $use_mt_structure \
    #                     --system_name T2837

    # python -u correlations_stratified.py \
    #                     --model_version $model_version

    python -u correlations_stratified_by_similarity_to_training.py \
                        --model_version $model_version

    python -u correlations_stratified_by_similarity_to_training__bootstraps.py \
                        --model_version $model_version \
                        --n_bootstraps 1000

done

