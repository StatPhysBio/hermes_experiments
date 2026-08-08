

### sampled mutations

I have here five sets of 50 mutations, three sets suggested by HERMES-amortized, two sets sampled at random.

I am playing with both the notions of stabilizing the pre-fusion conformation, and de-stabilizing the post-fusion conformation.

Mutations were selected in the following way:
1. `suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stabilize_prefusion.csv`: 50 mutations that are in the core of the **pre-fusion** conformation (average SASA <= 1) and have **highest** relative score of mutant over wild-type in the **pre-fusion** conformation (**maximum** `log_p_mt__minus__log_p_wt__pre`). Maximum of **two** mutations at the same site.
2. `suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__destabilize_postfusion.csv`: 50 mutations that are in the core of the **post-fusion** conformation (average SASA <= 1) and have **lowest** relative score of mutant over wild-type in the **pre-fusion** conformation (**minimum** `log_p_mt__minus__log_p_wt__post`). Maximum of **two** mutations at the same site.
3. `suggested_mutations__rsv_f__hermes_py_050_ft_casp12_perc0p5_relaxed_pred__stab_pre_destab_post.csv`: 50 mutations that have mutants favorable in pre-fusion (`log_p_mt__minus__log_p_wt__pre` > 0) and un-favorable in post-fusion (`log_p_mt__minus__log_p_wt__post` < 0), and have highest difference between them (**maximum** `log_p_mt__minus__log_p_wt__pre - log_p_mt__minus__log_p_wt__post`). Maximum of **two** mutations at the same site. Note that this is not perfect as it can be dominated by mutations that ar eonly mildly favored in one of the two directions, but it's a reasonable procedure. Also note that I did not constrain the selection to the core of either conformation.
4. `suggested_mutations__rsv_f__random_prefusion_core.csv`: 50 mutations randomly sampled from the core of the **pre-fusion** conformation (average SASA <= 1). Maximum of **two** mutations at the same site.
5. `suggested_mutations__rsv_f__random_postfusion_core.csv`: 50 mutations randomly sampled from the core of the **post-fusion** conformation (average SASA <= 1). Maximum of **two** mutations at the same site.


### pdbfiles

There are two pdbfiles. The post-fusion pdbfiles has the asymmetric unit along two chains instead of one. However, the residue number correspondence is one-to-one with the pre-fusion structure, so you can just easily "weave" the sequence into the sequential concatenation of the two chains (you're going to have to figure out the residue indices though).

1. pre-fusion: `4jhw_trimer.pdb`, chain `A`
2. post-fusion: `3rrr.pdb`, chains `A` and `B`, in this order


