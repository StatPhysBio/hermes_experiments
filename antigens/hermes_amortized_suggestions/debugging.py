
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# df_old = pd.read_csv('../rsv_f_hermes_amortized_suggested_v0/suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion.csv')

# df_new = pd.read_csv('rsv_f/suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_3.csv')

# mut_new = set(df_new['mutation'])
# mut_old = set(df_old['mutation'])

# print('size old', len(mut_old))
# print('size new', len(mut_new))
# print('intersection', len(mut_old.intersection(mut_new)))
# print('unique to new', len(mut_new - mut_old))
# print('unique to old', mut_old - mut_new)

# ## make new df with only intersection
# df_intersection = df_new[df_new['mutation'].isin(mut_old.intersection(mut_new))]

# df_intersection.to_csv('rsv_f/suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion__max_per_site_2.csv', index=False)



## analysis of differences in rosetta results between old and new

pdbid = '4jhw' # 4jhw, 3rrr
wt_mut = 'S55S'

df_old = pd.read_csv(f'rosetta_analysis/prospective_analysis//thirty_replicates_prospective/{pdbid}_total_metrics.csv')
df_new = pd.read_csv(f'rosetta_analysis/prospective_analysis/{pdbid}_total_metrics_canonical_seq.csv')


df_old = df_old[['mutation', 'overall_mean']]
df_new = df_new[['mutation', 'overall_mean']]

df_old = df_old.rename(columns={'overall_mean': 'overall_mean_old'})
df_new = df_new.rename(columns={'overall_mean': 'overall_mean_new'})

df_merged = df_old.merge(df_new, on='mutation', how='inner')


wt_old = df_old[df_old['mutation'] == wt_mut]['overall_mean_old'].values[0]
wt_new = df_new[df_new['mutation'] == wt_mut]['overall_mean_new'].values[0]

df_merged['hits_old'] = (wt_old - df_merged['overall_mean_old']) > 0
df_merged['hits_new'] = (wt_new - df_merged['overall_mean_new']) > 0


fig, axs = plt.subplots(1, 2, figsize=(12, 6))
axs[0].scatter(df_merged['overall_mean_old'], df_merged['overall_mean_new'])
# draw y=x line
axs[0].plot([df_merged['overall_mean_old'].min(), df_merged['overall_mean_old'].max()], [df_merged['overall_mean_old'].min(), df_merged['overall_mean_old'].max()], 'r--')
# identify wildtype point and annotate it
axs[0].scatter(wt_old, wt_new, marker='*', color='red', label='wildtype')
axs[0].legend()
axs[0].set_xlabel('overall_mean OLD')
axs[0].set_ylabel('overall_mean NEW')

# get confusion matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(df_merged['hits_old'], df_merged['hits_new'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['not hit', 'hit'])
disp.plot(ax=axs[1])
axs[1].set_title('Confusion Matrix of Hits (old vs new)')
axs[1].set_xlabel('NEW Hits')
axs[1].set_ylabel('OLD Hits')


plt.tight_layout()
plt.savefig(f'rsv_f/{pdbid}_rosetta_analysis_comparison_old_vs_new__overall_mean__canonical_seq.png')
plt.close()





