


python -u /gscratch/stf/gvisan01/hermes/suggest_antigen_stabilizing_mutations_hermes.py \
        --model_version hermes_py_050_ft_casp12_perc0p5_relaxed_pred \
        --pre_pdbpath ./pdbs/9v6r.pdb \
        --pre_chains B \
        --post_pdbpath ./pdbs/6egu.pdb \
        --post_chains B \
        --outdir ./ \
        --num_mutations 80 \
        --maximum_muts_same_site 3

