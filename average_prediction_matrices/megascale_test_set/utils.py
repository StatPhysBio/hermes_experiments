
import numpy as np

def get_score_and_denom_for_matrix_type(raw_score, matrix_type):

    if matrix_type == 'mean_all':
        return raw_score, 1
    
    elif matrix_type.startswith('mean_of_abs'):
        return np.abs(raw_score), 1
    
    elif matrix_type.startswith('mean_pred_stab'):
        if raw_score >= 0:
            return raw_score, 1
        else:
            return 0.0, 0
        
    elif matrix_type.startswith('mean_pred_destab'):
        if raw_score < 0:
            return raw_score, 1
        else:
            return 0.0, 0
        
    else:
        raise ValueError()
