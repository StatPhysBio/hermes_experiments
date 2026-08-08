#!/usr/bin/env python3
"""Compute backbone phi/psi/omega dihedral angles for all protein chains in a PDB or CIF file.

For each residue, also reports a proline Ramachandran HDR percentile score drawn from
Richardson-lab rama8000 empirical grids (trans-pro and cis-pro).  Omega is used to
select the appropriate grid: |omega| < 90° → cis, else → trans.

HDR percentile interpretation
------------------------------
pro_hdr_percentile is the smallest Highest Density Region (HDR) fraction that contains
the observed (phi, psi) point.  It equals sum(grid[grid >= d]) / sum(grid) where d is
the grid density at the observed angles.

  ~0.01 – 0.10  →  deep in the favored region
  ~0.98         →  MolProbity "favored" boundary
  ~0.998        →  MolProbity "allowed" boundary
  1.0           →  zero-density cell (outside the empirical distribution)
"""

import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.vectors import calc_dihedral as _bio_dihedral

_GRID_DIR = Path(__file__).parent
_N_BINS = 180
_STEP = 360.0 / _N_BINS          # 2.0 degrees
_CENTERS_START = -180.0 + _STEP / 2  # -179.0


# ---------------------------------------------------------------------------
# Grid loading and HDR table construction
# ---------------------------------------------------------------------------

def _parse_grid(path: Path) -> np.ndarray:
    """Parse a rama8000 .data file into a (_N_BINS, _N_BINS) array [psi-axis, phi-axis]."""
    grid = np.zeros((_N_BINS, _N_BINS))
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 3:
                phi, psi, val = float(parts[0]), float(parts[1]), float(parts[2])
                i_phi = int(round((phi - _CENTERS_START) / _STEP))
                i_psi = int(round((psi - _CENTERS_START) / _STEP))
                if 0 <= i_phi < _N_BINS and 0 <= i_psi < _N_BINS:
                    grid[i_psi, i_phi] = val
    return grid


def _build_hdr_table(grid: np.ndarray) -> np.ndarray:
    """For each grid cell, compute the HDR percentile = sum(grid[grid >= d]) / sum(grid).

    Ties (cells with identical density) all receive the same value: the cumulative
    mass from the mode down to and including the entire tied group.
    """
    total = grid.sum()
    if total == 0.0:
        return np.ones_like(grid)

    flat = grid.flatten()
    sort_idx = np.argsort(flat)          # ascending
    sorted_vals = flat[sort_idx]

    # Suffix cumulative sum: suffix_sum[i] = sum(sorted_vals[i:])
    suffix_sum = np.cumsum(sorted_vals[::-1])[::-1]

    # For tied groups, use the suffix_sum at the *first* element of the group
    # (first in ascending order = lowest position = largest suffix sum for that group).
    unique_vals, first_occ = np.unique(sorted_vals, return_index=True)
    ranks = np.searchsorted(unique_vals, sorted_vals)
    hdr_sorted = suffix_sum[first_occ[ranks]] / total

    hdr_flat = np.empty(len(flat))
    hdr_flat[sort_idx] = hdr_sorted
    return hdr_flat.reshape(grid.shape)


def _load_grids(transpro_path: Path, cispro_path: Path):
    """Return (trans_grid, trans_hdr_table, cis_grid, cis_hdr_table)."""
    trans_grid = _parse_grid(transpro_path)
    cis_grid   = _parse_grid(cispro_path)
    return trans_grid, _build_hdr_table(trans_grid), cis_grid, _build_hdr_table(cis_grid)


# ---------------------------------------------------------------------------
# Per-residue angle helpers
# ---------------------------------------------------------------------------

def _omega_deg(pp, k: int):
    """Return omega in degrees for residue k in polypeptide pp, or None if unavailable.

    Omega = dihedral(Cα(k-1), C(k-1), N(k), Cα(k)).
    Undefined for the first residue in each polypeptide segment (k == 0).
    """
    if k == 0:
        return None
    try:
        prev, curr = pp[k - 1], pp[k]
        return math.degrees(_bio_dihedral(
            prev["CA"].get_vector(),
            prev["C"].get_vector(),
            curr["N"].get_vector(),
            curr["CA"].get_vector(),
        ))
    except KeyError:
        return None


def _grid_indices(phi_deg, psi_deg):
    """Return (i_phi, i_psi) grid indices, clamped to valid range."""
    i_phi = int(round((float(phi_deg) - _CENTERS_START) / _STEP))
    i_psi = int(round((float(psi_deg) - _CENTERS_START) / _STEP))
    return max(0, min(_N_BINS - 1, i_phi)), max(0, min(_N_BINS - 1, i_psi))


def _lookup_hdr(hdr_table: np.ndarray, phi_deg, psi_deg):
    """Return the HDR percentile for (phi_deg, psi_deg), or '' if either is missing."""
    if phi_deg == "" or psi_deg == "":
        return ""
    i_phi, i_psi = _grid_indices(phi_deg, psi_deg)
    return round(float(hdr_table[i_psi, i_phi]), 6)


def _lookup_raw(grid: np.ndarray, phi_deg, psi_deg):
    """Return the raw probability density for (phi_deg, psi_deg), or '' if either is missing."""
    if phi_deg == "" or psi_deg == "":
        return ""
    i_phi, i_psi = _grid_indices(phi_deg, psi_deg)
    return round(float(grid[i_psi, i_phi]), 8)


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_dihedrals(
    structure_file: str,
    output_file: str,
    transpro_path: Path = _GRID_DIR / "rama8000-transpro.data",
    cispro_path: Path = _GRID_DIR / "rama8000-cispro.data",
) -> None:
    trans_grid, trans_hdr, cis_grid, cis_hdr = _load_grids(transpro_path, cispro_path)

    ext = os.path.splitext(structure_file)[1].lower()
    pdb_id = os.path.splitext(os.path.basename(structure_file))[0]
    parser = MMCIFParser(QUIET=True) if ext in (".cif", ".mmcif") else PDBParser(QUIET=True)

    structure = parser.get_structure(pdb_id, structure_file)
    builder = PPBuilder()

    rows = []
    for model in structure:
        for chain in model:
            chain_id = chain.get_id()
            for pp in builder.build_peptides(chain):
                for k, (residue, (phi, psi)) in enumerate(zip(pp, pp.get_phi_psi_list())):
                    het, resnum, icode = residue.get_id()

                    phi_deg = round(math.degrees(phi), 4) if phi is not None else ""
                    psi_deg = round(math.degrees(psi), 4) if psi is not None else ""

                    omega = _omega_deg(pp, k)
                    omega_deg = round(omega, 4) if omega is not None else ""

                    # Choose grid: cis if |omega| < 90°, trans otherwise (default when unknown)
                    if omega is not None and abs(omega) < 90.0:
                        grid, hdr_table, grid_label = cis_grid, cis_hdr, "cis"
                    else:
                        grid, hdr_table, grid_label = trans_grid, trans_hdr, "trans"

                    rows.append({
                        "pdb":               pdb_id,
                        "chain":             chain_id,
                        "resname":           residue.get_resname().strip(),
                        "resnum":            resnum,
                        "insertion_code":    icode.strip(),
                        "phi":               phi_deg,
                        "psi":               psi_deg,
                        "omega":             omega_deg,
                        "pro_hdr_percentile": _lookup_hdr(hdr_table, phi_deg, psi_deg),
                        "pro_raw_score":     _lookup_raw(grid, phi_deg, psi_deg),
                        "pro_grid":          grid_label,
                    })

    fieldnames = [
        "pdb", "chain", "resname", "resnum", "insertion_code",
        "phi", "psi", "omega",
        "pro_hdr_percentile", "pro_raw_score", "pro_grid",
    ]
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} residues to {output_file}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute backbone phi/psi/omega dihedrals and proline HDR percentile score."
    )
    ap.add_argument("structure_file", help="Input PDB (.pdb) or mmCIF (.cif) file")
    ap.add_argument("-o", "--output", default=None,
                    help="Output CSV file (default: <stem>_dihedrals.csv in current directory)")
    ap.add_argument("--transpro", default=None,
                    help=f"Path to transpro .data file (default: {_GRID_DIR}/rama8000-transpro.data)")
    ap.add_argument("--cispro", default=None,
                    help=f"Path to cispro .data file (default: {_GRID_DIR}/rama8000-cispro.data)")
    args = ap.parse_args()

    pdb_id = os.path.splitext(os.path.basename(args.structure_file))[0]
    output_file = args.output or f"{pdb_id}_dihedrals.csv"

    transpro_path = Path(args.transpro) if args.transpro else _GRID_DIR / "rama8000-transpro.data"
    cispro_path   = Path(args.cispro)   if args.cispro   else _GRID_DIR / "rama8000-cispro.data"

    compute_dihedrals(args.structure_file, output_file, transpro_path, cispro_path)


if __name__ == "__main__":
    main()
