

proteinmpnn_dir=/gscratch/spe/gvisan01/ProteinMPNN-copy/mutation_effect_prediction/

base_dir='/gscratch/spe/gvisan01/hermes_inference/hermes_experiments/antigens/sars_cov_2/'

model_version_list='v_48_030'

file_list='all_sites_single_chain_for_proteinmpnn.csv'

for file in $file_list
    do

    for model_version in $model_version_list
        do

        python -u $proteinmpnn_dir'zero_shot_mutation_effect_prediction__faster.py' \
                        --csv_file $base_dir$file \
                        --folder_with_pdbs $base_dir'pdbs/' \
                        --output_dir $base_dir'results_all_sites/proteinmpnn_'$model_version \
                        --use_mt_structure 0 \
                        --model_name $model_version \
                        --num_seq_per_target 10 \
                        --batch_size 10 \
                        --wt_pdb_column pdb \
                        --mutant_column mutation \
                        --mutant_chain_column chain

    done

done
