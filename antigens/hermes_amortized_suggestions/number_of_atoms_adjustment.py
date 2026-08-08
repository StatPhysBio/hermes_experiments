
import os
import json
from Bio import PDB

def count_atoms_per_chain(pdb_file: str) -> dict[str, int]:
    """
    Count the number of atoms in each chain of a PDB file.
    DOES NOT ADD hydrogens if they are missing, but also DOES NOT IGNORE hydrogens if they are present.

    Args:
        pdb_file: Path to the PDB file.

    Returns:
        A dictionary mapping chain ID to atom count.
    """
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("structure", pdb_file)

    atom_counts = {}
    for model in structure:
        for chain in model:
            chain_id = chain.id
            count = sum(1 for _ in chain.get_atoms())
            atom_counts[chain_id] = atom_counts.get(chain_id, 0) + count

    return atom_counts

def get_delta_atoms(wt_aa, mt_aa, include_hydrogens=False):
    '''
    returns num_atoms(mt_aa) - num_atoms(wt_aa)
    '''

    if include_hydrogens:
        aa_to_num_atoms = {
            'A': 13, 'R': 17, 'N': 12, 'D': 12, 'C': 11, 'Q': 14, 'E': 15, 'G': 5, 'H': 14, 'I': 13, 'L': 13, 'K': 16, 'M': 15, 'F': 13, 'P': 9, 'S': 9, 'T': 11, 'W': 17, 'Y': 14, 'V': 12
        }
    else:
        aa_to_num_atoms = {
            'A': 4, 'R': 8, 'N': 6, 'D': 6, 'C': 5, 'Q': 7, 'E': 7, 'G': 3, 'H': 7, 'I': 6, 'L': 6, 'K': 8, 'M': 7, 'F': 6, 'P': 5, 'S': 5, 'T': 6, 'W': 8, 'Y': 7, 'V': 6
        }
    
    return aa_to_num_atoms.get(mt_aa, 0) - aa_to_num_atoms.get(wt_aa, 0)


if __name__ == "__main__":
    pdb_files = [
        "rsv_f/pdbs/3rrr.pdb",
        "rsv_f/pdbs/4jhw_trimer.pdb",
        "denv_e/pdbs/1OAN.pdb",
        "denv_e/pdbs/1ok8.pdb",
    ]

    for pdb_file in pdb_files:
        atom_counts = count_atoms_per_chain(pdb_file)

        # save to json file
        output_file = pdb_file.replace(".pdb", "_atom_counts.json")
        with open(output_file, "w") as f:
            json.dump(atom_counts, f)
        
        print(f"Saved atom counts for {pdb_file} to {output_file}")
