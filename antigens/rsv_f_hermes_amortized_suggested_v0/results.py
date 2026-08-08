
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IDX_TO_AA = 'GPCAVILMFYWSTNQRHKDE'
AA_TO_IDX = {aa: i for i, aa in enumerate(IDX_TO_AA)}

BLOSUM62 = {
    'C': {'C': 9, 'S': -1, 'T': -1, 'A': 0, 'G': -3, 'P': -3, 'D': -3, 'E': -4, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': -2, 'Y': -2, 'F': -2},
    'S': {'C': -1, 'S': 4, 'T': 1, 'A': 1, 'G': 0, 'P': -1, 'D': 0, 'E': 0, 'Q': 0, 'N': 1, 'H': -1, 'R': -1, 'K': 0, 'M': -1, 'I': -2, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -2},
    'T': {'C': -1, 'S': 1, 'T': 5, 'A': 0, 'G': -2, 'P': -1, 'D': -1, 'E': -1, 'Q': -1, 'N': 0, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -2, 'Y': -2, 'F': -2},
    'A': {'C': 0, 'S': 1, 'T': 0, 'A': 4, 'G': 0, 'P': -1, 'D': -2, 'E': -1, 'Q': -1, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': -1, 'I': -1, 'L': -1, 'V': 0, 'W': -3, 'Y': -2, 'F': -2},
    'G': {'C': -3, 'S': 0, 'T': -2, 'A': 0, 'G': 6, 'P': -2, 'D': -1, 'E': -2, 'Q': -2, 'N': 0, 'H': -2, 'R': -2, 'K': -2, 'M': -3, 'I': -4, 'L': -4, 'V': -3, 'W': -2, 'Y': -3, 'F': -3},
    'P': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': 7, 'D': -1, 'E': -1, 'Q': -1, 'N': -1, 'H': -2, 'R': -2, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -4, 'Y': -3, 'F': -4},
    'D': {'C': -3, 'S': 0, 'T': -1, 'A': -2, 'G': -1, 'P': -1, 'D': 6, 'E': 2, 'Q': 0, 'N': 1, 'H': -1, 'R': -2, 'K': -1, 'M': -3, 'I': -3, 'L': -4, 'V': -3, 'W': -4, 'Y': -3, 'F': -3},
    'E': {'C': -4, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 2, 'E': 5, 'Q': 2, 'N': 0, 'H': 0, 'R': 0, 'K': 1, 'M': -2, 'I': -3, 'L': -3, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'Q': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': 0, 'E': 2, 'Q': 5, 'N': 0, 'H': 0, 'R': 1, 'K': 1, 'M': 0, 'I': -3, 'L': -2, 'V': -2, 'W': -2, 'Y': -1, 'F': -3},
    'N': {'C': -3, 'S': 1, 'T': 0, 'A': -2, 'G': 0, 'P': -2, 'D': 1, 'E': 0, 'Q': 0, 'N': 6, 'H': 1, 'R': 0, 'K': 0, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -4, 'Y': -2, 'F': -3},
    'H': {'C': -3, 'S': -1, 'T': -2, 'A': -2, 'G': -2, 'P': -2, 'D': -1, 'E': 0, 'Q': 0, 'N': 1, 'H': 8, 'R': 0, 'K': -1, 'M': -2, 'I': -3, 'L': -3, 'V': -3, 'W': -2, 'Y': 2, 'F': -1},
    'R': {'C': -3, 'S': -1, 'T': -1, 'A': -1, 'G': -2, 'P': -2, 'D': -2, 'E': 0, 'Q': 1, 'N': 0, 'H': 0, 'R': 5, 'K': 2, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': -3, 'Y': -2, 'F': -3},
    'K': {'C': -3, 'S': 0, 'T': -1, 'A': -1, 'G': -2, 'P': -1, 'D': -1, 'E': 1, 'Q': 1, 'N': 0, 'H': -1, 'R': 2, 'K': 5, 'M': -1, 'I': -3, 'L': -2, 'V': -2, 'W': -3, 'Y': -2, 'F': -3},
    'M': {'C': -1, 'S': -1, 'T': -1, 'A': -1, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': 0, 'N': -2, 'H': -2, 'R': -1, 'K': -1, 'M': 5, 'I': 1, 'L': 2, 'V': 1, 'W': -1, 'Y': -1, 'F': 0},
    'I': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -3, 'R': -3, 'K': -3, 'M': 1, 'I': 4, 'L': 2, 'V': 3, 'W': -3, 'Y': -1, 'F': 0},
    'L': {'C': -1, 'S': -2, 'T': -1, 'A': -1, 'G': -4, 'P': -3, 'D': -4, 'E': -3, 'Q': -2, 'N': -3, 'H': -3, 'R': -2, 'K': -2, 'M': 2, 'I': 2, 'L': 4, 'V': 1, 'W': -2, 'Y': -1, 'F': 0},
    'V': {'C': -1, 'S': -2, 'T': 0, 'A': 0, 'G': -3, 'P': -2, 'D': -3, 'E': -2, 'Q': -2, 'N': -3, 'H': -3, 'R': -3, 'K': -2, 'M': 1, 'I': 3, 'L': 1, 'V': 4, 'W': -3, 'Y': -1, 'F': -1},
    'W': {'C': -2, 'S': -3, 'T': -2, 'A': -3, 'G': -2, 'P': -4, 'D': -4, 'E': -3, 'Q': -2, 'N': -4, 'H': -2, 'R': -3, 'K': -3, 'M': -1, 'I': -3, 'L': -2, 'V': -3, 'W': 11, 'Y': 2, 'F': 1},
    'Y': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -3, 'D': -3, 'E': -2, 'Q': -1, 'N': -2, 'H': 2, 'R': -2, 'K': -2, 'M': -1, 'I': -1, 'L': -1, 'V': -1, 'W': 2, 'Y': 7, 'F': 3},
    'F': {'C': -2, 'S': -2, 'T': -2, 'A': -2, 'G': -3, 'P': -4, 'D': -3, 'E': -3, 'Q': -3, 'N': -3, 'H': -1, 'R': -3, 'K': -3, 'M': 0, 'I': 0, 'L': 0, 'V': -1, 'W': 1, 'Y': 3, 'F': 6}
}


def parse_rosetta_scores():
    # just need to normalize by the wt value
    wt_mut = 'S55S'

    rosetta_scores_dict = {}

    for key, pdbid in zip(['pre_pos', 'post_neg'], ['4jhw', '3rrr']):
        
        df = pd.read_csv(f'{pdbid}_totalmetrics.csv')

        # subtract wt value and flip sign so higher is better
        df['rosetta_delta_reu'] = df.loc[df['mutation'] == wt_mut]['top5_avg'].values[0] - df['top5_avg']

        if key == 'pre_pos':
            rosetta_scores_dict[key] = {mut: int(score > 0) for mut, score in zip(df['mutation'].values, df['rosetta_delta_reu'].values)}
        elif key == 'post_neg':
            rosetta_scores_dict[key] = {mut: int(score < 0) for mut, score in zip(df['mutation'].values, df['rosetta_delta_reu'].values)}
        else:
            raise ValueError(f'Invalid key {key}')

    mutations_in_pre_and_post = list(set(list(rosetta_scores_dict['pre_pos'].keys())).intersection(set(list(rosetta_scores_dict['post_neg'].keys()))))
    
    rosetta_scores_dict['pre_pos_post_neg'] = {
        mut: int(bool(rosetta_scores_dict['pre_pos'][mut]) and bool(rosetta_scores_dict['post_neg'][mut]))
        for mut in mutations_in_pre_and_post
    }

    return rosetta_scores_dict

def plot_mutation_heatmap(mutations, ax, fontsize):
    num_aas = len(IDX_TO_AA)
    counts = np.zeros((num_aas, num_aas))
    for mut in mutations:
        wt = mut[0]
        mt = mut[-1]
        if wt in AA_TO_IDX and mt in AA_TO_IDX:
            counts[AA_TO_IDX[wt]][AA_TO_IDX[mt]] += 1
    im = ax.imshow(counts, cmap="viridis")
    ax.set_xticks(range(num_aas))
    ax.set_xticklabels(list(IDX_TO_AA), fontsize=fontsize-1)
    ax.set_yticks(range(num_aas))
    ax.set_yticklabels(list(IDX_TO_AA), fontsize=fontsize-1)
    ax.set_xlabel("Mutant", fontsize=fontsize+1)
    ax.set_ylabel("Wildtype", fontsize=fontsize+1)
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize)
    return ax


if __name__ == '__main__':

    selection_key_to_csvpath = {
        'prefusion_core_stab': ('suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion.csv', 'delta_logit', 'pre_pos'),
        'prefusion_core_random': ('suggested_mutations__rsv_f__random_prefusion_core.csv', None, 'pre_pos'),
        'postfusion_core_destab': ('suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__destabilize_postfusion.csv', 'delta_logit', 'post_neg'),
        'postfusion_core_random': ('suggested_mutations__rsv_f__random_postfusion_core.csv', None, 'post_neg'),
        'stab_pre_destab_post': ('suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post.csv', 'delta_logit_pre__minus__delta_logit_post', 'pre_pos_post_neg'),
    }

    import json
    filename = 'rosetta_scores_dict.json'

    overwrite = False

    if not os.path.exists(filename) or overwrite:
        rosetta_scores_dict = parse_rosetta_scores()
        with open(filename, 'w+') as f:
            json.dump(rosetta_scores_dict, f, indent=4)
    else:
        with open(filename, 'r') as f:
            rosetta_scores_dict = json.load(f)

    print()
    for selection_key, (csvpath, column, rosetta_key) in selection_key_to_csvpath.items():

        df = pd.read_csv(csvpath)
        mutations = df['mutation']

        ros_hits = sum([rosetta_scores_dict[rosetta_key][mut] for mut in mutations])
        total = len(mutations)

        print(f'{selection_key}:\t{ros_hits} / {total} rosetta hits')
        print()


        fontsize = 17

        # Determine layout based on whether column exists
        if column is not None:
            fig, axes = plt.subplots(1, 4, figsize=(24, 6))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes = [None, axes[0], axes[1], axes[2]]

        ## plot hits as a function of the cutoff
        if column is not None:
            cutoffs = np.sort(df[column].unique())
            hits_at_cutoff = []
            for cutoff in cutoffs:
                muts_at_cutoff = df.loc[df[column] >= cutoff]['mutation']
                ros_hits_at_cutoff = sum([rosetta_scores_dict[rosetta_key][mut] for mut in muts_at_cutoff])
                hits_at_cutoff.append(ros_hits_at_cutoff / len(muts_at_cutoff) if len(muts_at_cutoff) > 0 else 0)

            axes[0].plot(np.arange(1, len(cutoffs)+1)[::-1], hits_at_cutoff, marker='o')
            axes[0].set_ylim(0, 1.1)
            axes[0].set_xlabel('Number of sorted mutations', fontsize=fontsize)
            axes[0].set_ylabel('Fraction of Rosetta Hits', fontsize=fontsize)
            axes[0].set_title('Rosetta Hits vs Cutoff', fontsize=fontsize+2)
            axes[0].tick_params(axis='both', labelsize=fontsize)
            axes[0].grid()

        ## plot mutation heatmaps split by rosetta hits vs misses
        hits = [mut for mut in mutations if rosetta_scores_dict[rosetta_key][mut] == 1]
        misses = [mut for mut in mutations if rosetta_scores_dict[rosetta_key][mut] == 0]

        plot_mutation_heatmap(hits, axes[1], fontsize)
        axes[1].set_title('Rosetta Hits', fontsize=fontsize+2)
        plot_mutation_heatmap(misses, axes[2], fontsize)
        axes[2].set_title('Rosetta Misses', fontsize=fontsize+2)

        ## plot distribution of blosum scores for hits vs misses
        blosum_scores_hits = []
        blosum_scores_misses = []
        for mut in mutations:
            wt = mut[0]
            mt = mut[-1]
            if wt in AA_TO_IDX and mt in AA_TO_IDX:
                blosum_score = BLOSUM62[wt][mt]
                if rosetta_scores_dict[rosetta_key][mut] == 1:
                    blosum_scores_hits.append(blosum_score)
                else:
                    blosum_scores_misses.append(blosum_score)

        axes[3].violinplot([blosum_scores_hits, blosum_scores_misses], showmeans=True)
        jitter_hits = np.random.uniform(-0.15, 0.15, size=len(blosum_scores_hits))
        jitter_misses = np.random.uniform(-0.15, 0.15, size=len(blosum_scores_misses))
        axes[3].scatter(np.ones(len(blosum_scores_hits)) + jitter_hits, blosum_scores_hits, color='blue', alpha=0.5)
        axes[3].scatter(np.ones(len(blosum_scores_misses)) * 2 + jitter_misses, blosum_scores_misses, color='blue', alpha=0.5)
        axes[3].set_xticks([1, 2])
        axes[3].set_xticklabels(['Rosetta Hits', 'Rosetta Misses'], fontsize=fontsize)
        axes[3].tick_params(axis='y', labelsize=fontsize)
        axes[3].set_ylabel('BLOSUM62 Score', fontsize=fontsize)
        axes[3].set_title('BLOSUM62 Distribution', fontsize=fontsize+2)
        axes[3].grid()

        plt.suptitle(selection_key, fontsize=fontsize+4)
        plt.tight_layout()
        plt.savefig(f'{selection_key}_combined.png')
        plt.close()


