
import os
import numpy as np
import pandas as pd

df = pd.read_csv('structural_info.csv')

df_pre = df.loc[df['pdb'] == '4jhw_trimer']
df_pre = df_pre.loc[df_pre['chain'] == 'A']
df_pre = df_pre.sort_values('resnum', kind='mergesort')
df_pre = df_pre.sort_values('chain', kind='mergesort')

df_post = df.loc[df['pdb'] == '3rrr']
df_post = df_post.loc[df_post['chain'].isin(['A', 'B'])]
df_post = df_post.sort_values('resnum', kind='mergesort')
df_post = df_post.sort_values('chain', kind='mergesort')

pre_seq = ''.join(df_pre['resname'].values.tolist())
post_seq = ''.join(df_post['resname'].values.tolist())


from Bio import Align
aligner = Align.PairwiseAligner()
aligner.mode = "global"  # or "local"


alignment = aligner.align(pre_seq, post_seq)[0]

print(alignment)

print()

# print(max(df_post.loc[df_post['chain'] == 'A']['resnum'].values))
# print(min(df_post.loc[df_post['chain'] == 'B']['resnum'].values))

for i, row in df_pre.iterrows():

    post = df_post.loc[np.logical_and(df_post['resname'] == row['resname'],
                                      df_post['resnum'] == row['resnum'])]
    
    assert len(post) <= 1
    if len(post) == 1:
        assert row['resname'] == post['resname'].values[0]
        assert row['resnum'] == post['resnum'].values[0]

print('perfect correspondence! just possibly some holes here and there')
print()
