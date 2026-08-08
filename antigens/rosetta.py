

import glob
import os
import pandas as pd
import re
import argparse

def get_unmodeled_residues(pdb_file_path):
    """
    Parses a PDB file to find gaps in residue numbering, which correspond to
    unmodeled regions in the protein structure.

    Args:
        pdb_file_path (str): The full path to the PDB file.

    Returns:
        dict: A dictionary where keys are chain IDs and values are lists of tuples.
              Each tuple represents a gap and contains the (start, end)
              residue numbers of that unmodeled region (inclusive).
    """
    if not os.path.exists(pdb_file_path):
        print(f"Error: PDB file not found at '{pdb_file_path}'")
        return {}

    chain_residues = {}

    # First pass: Collect all unique residue numbers for each chain
    with open(pdb_file_path, 'r') as pdb_file:
        for line in pdb_file:
            if line.startswith("ATOM"):
                try:
                    chain_id = line[21]
                    res_seq = int(line[22:26])
                    if chain_id not in chain_residues:
                        chain_residues[chain_id] = set()
                    chain_residues[chain_id].add(res_seq)
                except (ValueError, IndexError):
                    continue # Ignore malformed lines

    unmodeled_regions = {}
    # Second pass: Identify gaps for each chain
    for chain_id, residues in chain_residues.items():
        if not residues:
            continue

        unmodeled_regions[chain_id] = []
        sorted_residues = sorted(list(residues))

        for i in range(len(sorted_residues) - 1):
            current_res = sorted_residues[i]
            next_res = sorted_residues[i+1]
            
            if next_res - current_res > 1:
                gap_start = current_res + 1
                gap_end = next_res - 1
                unmodeled_regions[chain_id].append((gap_start, gap_end))

    return unmodeled_regions

def remove_multiple_gaps(sequence, gap_boundaries, sequence_start_residue):
    """
    Removes multiple, non-contiguous segments from a protein sequence.
    """
    sorted_boundaries = sorted(gap_boundaries, key=lambda x: x[0])
    last_kept_index = 0
    final_sequence_parts = []

    for start_res, end_res in sorted_boundaries:
        start_index = start_res - sequence_start_residue
        end_index = end_res - sequence_start_residue

        if start_index < len(sequence) and end_index >= 0:
            start_index = max(0, start_index)
            if start_index >= last_kept_index:
                final_sequence_parts.append(sequence[last_kept_index:start_index])
                last_kept_index = end_index + 1

    if last_kept_index < len(sequence):
        final_sequence_parts.append(sequence[last_kept_index:])

    return "".join(final_sequence_parts)

def generate_all_variants_flat_dict(native_seq, mutations, chains_list, residues_list):
    """
    Generates all 20 possible variants (including the wild-type) for
    specified sites and stores them in a single large dictionary.
    """
    all_variants = {}
    canonical_amino_acids = "ACDEFGHIKLMNPQRSTVWY"

    for mutation, chains, residues in zip(mutations, chains_list, residues_list):

        match = re.match(r"([A-Z])(\d+)([A-Z]?)", mutation, re.IGNORECASE)
        if not match:
            print(f"Warning: Skipping invalid mutation format: {mutation}")
            continue

        original_aa, position_str, _ = match.groups()
        position = int(position_str)
        index = position - 1

        # --- Validation checks ---
        if not (0 <= index < len(native_seq)):
            print(f"Warning: Position {position} is out of bounds for {mutation}. Skipping.")
            continue
        if native_seq[index].upper() != original_aa.upper():
            print(f"Warning: Mismatch at position {position} for {mutation}. "
                  f"Expected {original_aa} but found {native_seq[index]}. Skipping.")
            continue

        # --- FIX IS HERE ---
        # This loop correctly iterates through each amino acid, assigning it to 'new_aa'.
        # Your previous loop had a syntax error and wasn't updating the variable.
        for new_aa in canonical_amino_acids:
            sequence_list = list(native_seq)
            sequence_list[index] = new_aa
            variant_seq = "".join(sequence_list)

            variant_key = f"{original_aa.upper()}{position}{new_aa.upper()}"

            # Assign the sequence directly to the key in the flat dictionary
            all_variants[variant_key] = (variant_seq, chains, residues)

    return all_variants


THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))

SLURM_SETUP = "#!/bin/bash\n\
#SBATCH --job-name={jobname}\n\
#SBATCH --account={account}\n\
#SBATCH --partition={partition}\n{gpu_text}\
#SBATCH --nodes=1\n\
#SBATCH --ntasks-per-node={num_cores}\n\
#SBATCH --time={walltime}\n\
#SBATCH --mem={memory}\n{email_text}\
#SBATCH -e {dumpfiles_folder}/{jobname}.err\n\
#SBATCH -o {dumpfiles_folder}/{jobname}.out"


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-A',  '--account', type=str, default='spe')
    parser.add_argument('-P',  '--partition', type=str, default='cpu-g2')
    parser.add_argument('-G',  '--use_gpu', type=int, default=0, choices=[0, 1])
    parser.add_argument('-C',  '--num_cores', type=int, default=1)
    parser.add_argument('-W',  '--walltime', type=str, default='5:00:00')
    parser.add_argument('-M',  '--memory', type=str, default='8G')
    parser.add_argument('-E',  '--send_emails', type=int, default=0, choices=[0, 1])
    parser.add_argument('-EA', '--email_address', type=str, default=None)
    parser.add_argument('-df', '--dumpfiles_folder', type=str, default='/gscratch/scrubbed/gvisan01/rosetta_dumpfiles/')
    parser.add_argument('--pdbpath', type=str, required=True)
    parser.add_argument('--csvpath', type=str, required=True)
    parser.add_argument('--mutant_column', type=str, default='mutation')
    parser.add_argument('--chains_column', type=str, default='chain')
    parser.add_argument('--residues_column', type=str, default='residues')
    parser.add_argument('--native_seq', type=str, required=True)    
    parser.add_argument('--output_folder', type=str, required=True)    
    parser.add_argument('--num_repeats', type=int, default=10)    
    args = parser.parse_args()

    os.makedirs(args.dumpfiles_folder, exist_ok=True)

    if args.use_gpu:
        gpu_text = '#SBATCH --gres=gpu:1\n'
    else:
        gpu_text = ''
    
    if args.send_emails:
        email_text = f'#SBATCH --mail-type=ALL\n#SBATCH --mail-user={args.email_address}\n#SBATCH --export=all\n'
    else:
        email_text = ''

    df = pd.read_csv(args.csvpath)
    mutations_to_generate = list(df[args.mutant_column].values)
    chains_list = list(df[args.chains_column].values)
    residues_list = list(df[args.residues_column].values)

    # --- Main Logic ---
    print(f"Finding unmodeled regions in '{args.pdbpath}' for chains: {', '.join(df)}")
    all_gaps_by_chain = get_unmodeled_residues(args.pdbpath)

    if not all_gaps_by_chain:
        print(f"Error: Could not find any chain information in the PDB file. Exiting.")
        exit()

    mutation_dict = generate_all_variants_flat_dict(args.native_seq, mutations_to_generate, chains_list, residues_list)

    os.makedirs(args.output_folder, exist_ok=True)

    key_seq_pairs = sorted(mutation_dict.items()) # guarantee consistent ordering

    for key, (mutated_seq, chains_str, residues_str) in key_seq_pairs:
        chains_to_process = chains_str.split('-')
        residues = list(map(int, residues_str.split('-')))

        # Get the portion of the sequence corresponding to the PDB structure
        mutated_seq_adj = mutated_seq[residues[0]-1:residues[1]]
        native_seq_adj = args.native_seq[residues[0]-1:residues[1]]
        
        # --- MODIFICATION START: Process each chain independently ---
        mutated_final_seqs_per_chain = []
        native_final_seqs_per_chain = []

        for chain_id in chains_to_process:
            # Get the gaps for this specific chain. Default to empty list if chain not found or has no gaps.
            resi_boundaries = all_gaps_by_chain.get(chain_id, [])
            print(f"  Processing chain {chain_id} with {len(resi_boundaries)} gap(s).")
            
            # Generate the final sequence for this chain by removing its specific gaps
            native_seq_final = remove_multiple_gaps(native_seq_adj, resi_boundaries, residues[0])
            mutated_seq_final = remove_multiple_gaps(mutated_seq_adj, resi_boundaries, residues[0])

            native_final_seqs_per_chain.append(native_seq_final)
            mutated_final_seqs_per_chain.append(mutated_seq_final)

        # --- MODIFICATION END ---

        # Join the list of individually processed sequences with commas for the --seq argument
        final_mutated_seq_arg = ",".join(mutated_final_seqs_per_chain)
        
        # write slurm job

        for repeat in range(1, args.num_repeats+1):

            design_name = f'{key}_{repeat}'

            slurm_script = SLURM_SETUP.format(
                jobname=design_name,
                account=args.account,
                partition=args.partition,
                gpu_text=gpu_text,
                num_cores=args.num_cores,
                walltime=args.walltime,
                memory=args.memory,
                email_text=email_text,
                dumpfiles_folder=args.dumpfiles_folder
            )

            slurm_script += f'\npython /gscratch/stf/gvisan01/hermes_inference/hermes_experiments/antigens/rosetta_single.py \
                                    --pdbpath {args.pdbpath} \
                                    --seqs {final_mutated_seq_arg} \
                                    --chains {",".join(chains_to_process)} \
                                    --design_name {design_name} \
                                    --output_folder {args.output_folder}'      
            
            slurm_script_filepath = 'job.slurm'
            with open(slurm_script_filepath, 'w') as f:
                f.write(slurm_script)
            os.system(f'sbatch {slurm_script_filepath}')

