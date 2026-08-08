
import os
import json
from pathlib import Path
from pyrosetta import init, create_score_function, pose_from_pdb
from pyrosetta.rosetta.core.select.movemap import MoveMapFactory
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue, SwitchResidueTypeSetMover
import argparse

# --- Hardcoded Arguments from your command ---

ALLOW_BACKBONE_MOVEMENT = True
RELAX_CYCLES = 5

# --- Helper Function: 1-letter to 3-letter residue name map ---
one_to_three = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN', 
    'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS', 
    'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP', 
    'Y': 'TYR', 'V': 'VAL'
}


def thread_sequence_to_chain(pose, sequence, chain):
    """
    Mutates residues on a specific chain to match the target sequence.
    This is a simple substitution and does not optimize side-chain positions.
    """
    pdb_info = pose.pdb_info()
    # Get a list of Rosetta residue numbers that belong to the specified chain.
    chain_residues = [i for i in range(1, pose.total_residue() + 1) if pdb_info.chain(i) == chain]

    # Iterate through the target sequence and the corresponding residue indices.
    for seq_res, res_index in zip(sequence, chain_residues):
        # Convert 1-letter amino acid code to 3-letter code.
        resname = one_to_three.get(seq_res.upper())
        # Create a 'MutateResidue' mover, which is a Rosetta command to perform a mutation.
        mutator = MutateResidue(res_index, resname)
        # Apply the mutation to the pose.
        mutator.apply(pose)


# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdbpath', type=str, required=True)
    parser.add_argument('--seqs', type=str, required=True, help='comma-separated list of sequences')
    parser.add_argument('--chains', type=str, required=True, help='comma-separated list of chain ids')
    parser.add_argument('--design_name', type=str, required=True, help='e.g. T1009A_2 where the integer is the repeat number')
    parser.add_argument('--output_folder', type=str, required=True)
    args = parser.parse_args()

    PDB_PATH = args.pdbpath

    DESIGN_NAME_PREFIX = Path(PDB_PATH).stem


    os.makedirs(args.output_folder, exist_ok=True)

    SEQUENCES = args.seqs.split(',')
    CHAINS = args.chains.split(',')

    DESIGN_NAME = DESIGN_NAME_PREFIX + '_' + args.design_name

    # 1. Initialize PyRosetta. This sets up the database paths and random number generator.
    init()

    # 2. Load the PDB file into a Rosetta 'Pose' object.
    # A Pose is Rosetta's internal representation of a molecular structure.
    pose = pose_from_pdb(PDB_PATH)

    # 3. Convert the pose to a full-atom representation.
    # This ensures all atoms (including hydrogens) are present, which is
    # necessary for accurate energy calculations with the ref2015 score function.
    SwitchResidueTypeSetMover("fa_standard").apply(pose)

    # 4. Create the 'ref2015' score function.
    # This is a complex energy function used to evaluate the physical realism of a protein structure.
    score_function = create_score_function('ref2015')

    # 5. Thread the new sequences onto the specified chains.
    # This loop calls the function to mutate each chain (A, B, C) to the new sequence.
    for seq, chain in zip(SEQUENCES, CHAINS):
        print(f"Threading sequence to chain {chain}...")
        thread_sequence_to_chain(pose, seq, chain)

    # 6. Set up and run the FastRelax protocol to refine the structure.
    print(f"Relaxing the structure ({RELAX_CYCLES} cycles)...")
    # The FastRelax mover performs cycles of packing and minimization to find a low-energy conformation.
    relaxer = FastRelax(RELAX_CYCLES)
    relaxer.set_scorefxn(score_function)

    # 7. Define which parts of the protein are allowed to move during relaxation.
    # A 'MoveMap' specifies the degrees of freedom (DoF).
    movemap_factory = MoveMapFactory()
    movemap_factory.all_jumps(False)  # Do not allow rigid body movement between chains.
    movemap_factory.all_chi(True)     # Allow all side-chain torsion angles to move.
    movemap_factory.all_bb(ALLOW_BACKBONE_MOVEMENT) # Allow backbone torsion angles to move.
    relaxer.set_movemap_factory(movemap_factory)
    
    # 8. Apply the relaxation protocol to the pose.
    relaxer.apply(pose)

    # # 9. Save the final relaxed PDB structure.
    # output_pdb = f"{OUTPUT_PREFIX}{DESIGN_NAME}_Relaxed.pdb"
    # pose.dump_pdb(output_pdb)
    # print(f"Relaxed structure saved to {output_pdb}")

    # 10. Calculate the final score and save it to a JSON file.
    final_score = score_function.score(pose)
    results = {"name": DESIGN_NAME, "REU": final_score}
    output_file = os.path.join(args.output_folder, f"{DESIGN_NAME}_REU_out.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {output_file}")