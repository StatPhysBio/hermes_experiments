



                        
# python -u correlations.py \
#                     --model_version 'thermompnn' \
#                     --normalize_by_average_prediction 0

python -u correlations_stratified.py \
                    --model_version 'thermompnn'    

# python -u correlations_stratified_by_similarity_to_training.py \
#                     --model_version 'thermompnn'
