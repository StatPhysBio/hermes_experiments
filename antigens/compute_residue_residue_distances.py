
import os
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch, Selection


if __name__ == '__main__':

    for antigen in ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']:

        mutations_df = pd.read_csv(f'{antigen}/mutations.csv', index_col=0)

        # only consider pre-fusion pdb, which is what's in mutations_df
        pre_fusion_pdb = mutations_df['pdb'].unique()
        assert len(pre_fusion_pdb) == 1, f"Expected only one pre-fusion pdb, but found {len(pre_fusion_pdb)}"
        pre_fusion_pdb = pre_fusion_pdb[0]

        # load the pre-fusion pdb with biopython
        pdbpath = f"{antigen}/pdbs/{pre_fusion_pdb}.pdb"
        parser = PDBParser()
        structure = parser.get_structure(pre_fusion_pdb, pdbpath)

        # consider all chains
        chains = [chain.id for chain in structure.get_chains()]
        first_chain = chains[0]
        print(chains)

        model = structure[0]

        def get_residue(chain_id, resnum):
            try:
                return model[chain_id][(' ', resnum, ' ')]
            except KeyError:
                return None

        rows = []
        results = {}
        for group, group_df in mutations_df.groupby('label'):

            mutations = group_df['mutation'].tolist()
            resnums = [int(mutation[1:-1]) for mutation in mutations]

            results[group] = {}

            for center_resnum in resnums:
                other_resnums = [r for r in resnums if r != center_resnum]

                results[group][center_resnum] = {}

                center_res = get_residue(first_chain, center_resnum)
                if center_res is None or 'CA' not in center_res:
                    print(f"WARNING: no CA for {first_chain}{center_resnum}, skipping")
                    continue
                center_ca = center_res['CA'].coord

                for other_resnum in other_resnums:
                    for chain_id in chains:

                        other_res = get_residue(chain_id, other_resnum)
                        if other_res is None:
                            continue

                        # CA-CA distance between the center residue in first_chain and the other residue in this chain
                        ca_ca = np.nan
                        if 'CA' in other_res:
                            ca_ca = float(np.linalg.norm(center_ca - other_res['CA'].coord))

                        # minimum distance between the center CA and any atom of the other residue
                        other_coords = np.array([atom.coord for atom in other_res.get_atoms()])
                        ca_min = float(np.min(np.linalg.norm(other_coords - center_ca, axis=1)))

                        rows.append({
                            'label': group,
                            'center_chain': first_chain,
                            'center_resnum': center_resnum,
                            'other_chain': chain_id,
                            'other_resnum': other_resnum,
                            'same_chain': chain_id == first_chain,
                            'ca_ca_distance': ca_ca,
                            'ca_min_atom_distance': ca_min,
                        })

        distances_df = pd.DataFrame(rows)

        # for each (center_resnum, other_resnum) pair, keep only the chain of the closest copy of the
        # other residue, as measured by CA-CA distance (NaNs sort last, so they only win if nothing else)
        distances_df = (distances_df
                        .sort_values('ca_ca_distance')
                        .drop_duplicates(subset=['label', 'center_resnum', 'other_resnum'], keep='first')
                        .sort_values(['label', 'center_resnum', 'other_resnum'])
                        .reset_index(drop=True))

        for row in distances_df.itertuples():
            results[row.label][row.center_resnum][row.other_resnum] = \
                (row.other_chain, row.ca_ca_distance, row.ca_min_atom_distance)

        outpath = f'{antigen}/residue_residue_distances.csv'
        distances_df.to_csv(outpath, index=False)
        print(f"Wrote {len(distances_df)} distances to {outpath}")
        print(distances_df.to_string())

        # for each (label, center_resnum), does it have at least one structural neighbor
        # among the other residues in the same label (ca_min_atom_distance < 10.0)?
        has_neigh = (distances_df['ca_min_atom_distance'] < 10.0)
        neigh_pairs = set(
            map(tuple, distances_df.loc[has_neigh, ['label', 'center_resnum']].values)
        )

        mutations_df['has_struc_neigh_in_label'] = [
            int((label, int(mutation[1:-1])) in neigh_pairs)
            for label, mutation in zip(mutations_df.index, mutations_df['mutation'])
        ]

        mutations_outpath = f'{antigen}/mutations.csv'
        mutations_df.to_csv(mutations_outpath)
        print(f"Wrote {mutations_df['has_struc_neigh_in_label'].sum()} residues with a "
              f"structural neighbor in label to {mutations_outpath}")


