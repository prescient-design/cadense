"""Structural quality checks for Cadense's paired variable-domain PDBs."""

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import fastpdb
import numpy as np
from scipy.spatial import cKDTree

POLICY = "updated_structural_qc_v1"


class InvalidStructure(ValueError):
    """An individual sample cannot be scored and needs replacing."""


@dataclass(frozen=True)
class Antibody:
    heavy: str
    light: str
    heavy_length: int
    light_length: int
    h3: range  # zero-based positions in the input heavy chain


def number_antibodies(pairs: dict[str, dict[str, str]]) -> dict[str, Antibody]:
    """Number each distinct chain once, before any weights are loaded."""
    import hmmer
    from anarci import anarci

    for name, chains in pairs.items():
        if len(chains) != 2:
            raise ValueError(
                f"Structural QC requires a heavy and a light chain for {name}. "
                "Provide both chains or use --num-samples N to skip QC."
            )

    sequences = list(dict.fromkeys(seq for chains in pairs.values() for seq in chains.values()))
    # Use unique, predictable query names independent of user IDs and PDB chain labels.
    numbering, details, _ = anarci(
        [(f"chain_{i}", seq) for i, seq in enumerate(sequences)],
        scheme="aho",
        allowed_species=["alpaca", "rabbit", "rhesus", "pig", "rat", "human", "mouse"],
        hmmerpath=hmmer.BIN_DIR,
        ncpu=1,
    )
    domains = dict(zip(sequences, zip(numbering, details, strict=True), strict=True))

    result = {}
    for name, chains in pairs.items():
        roles = {}
        for chain, sequence in chains.items():
            hits, info = domains[sequence]
            if not hits or len(hits) != 1 or not info or len(info) != 1:
                raise ValueError(f"Expected one numbered antibody domain for {name} chain {chain}")
            kind = info[0]["chain_type"]
            role = "L" if kind in {"K", "L"} else kind
            if role not in {"H", "L"} or role in roles or (chain in {"H", "L"} and chain != role):
                raise ValueError(f"Expected one heavy and one light chain for {name}. Check the chain labels.")
            roles[role] = chain

        heavy, light = roles["H"], roles["L"]
        sequence = chains[heavy]
        columns, offset, _ = domains[sequence][0][0]
        aligned = "".join(aa for _, aa in columns)
        # The benchmark uses zero-based AHo columns [108, 137). Count nongaps
        # from the alignment start to avoid matching a repeated motif elsewhere.
        start = offset + len(aligned[:108].replace("-", ""))
        stop = start + len(aligned[108:137].replace("-", ""))
        if not sequence.startswith(aligned.replace("-", ""), offset) or not 0 < start < stop < len(sequence):
            raise ValueError(f"Could not map CDR-H3 and its flanking residues for {name}")
        result[name] = Antibody(heavy, light, len(sequence), len(chains[light]), range(start, stop))
    return result


@dataclass(frozen=True)
class Scores:
    chain_sep: float
    normalized_hl_separation: float
    n_clashes: int
    n_residues: int
    h3_rama_outliers: int
    h3_length: int
    omega_outliers: int
    omega_evaluated: int

    def failures(self) -> list[str]:
        """Inclusive upper bounds from the paired-antibody benchmark."""
        checks = {
            "chain_sep": self.chain_sep <= 8.0,
            "normalized_hl_separation": self.normalized_hl_separation <= 2.0,
            "n_clashes": self.n_clashes <= math.floor(1.2 * self.n_residues),
            "h3_rama_outliers": self.h3_rama_outliers <= math.floor(0.30 * self.h3_length),
            "omega_outlier_fraction": self.omega_evaluated > 0 and self.omega_outliers / self.omega_evaluated <= 0.025,
        }
        return [name for name, passed in checks.items() if not passed]


@cache
def rama_reference() -> np.ndarray:
    from MDAnalysis.analysis.data.filenames import Rama_ref

    reference = np.load(Rama_ref)
    if reference.shape != (90, 90) or not np.isfinite(reference).all():
        raise RuntimeError("Unexpected MDAnalysis Ramachandran reference grid")
    return reference


def _dihedral(a, b, c, d):
    """Signed angle between the two planes around each central bond, in degrees."""
    axis = c - b
    lengths = np.linalg.norm(axis, axis=1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise InvalidStructure("Degenerate backbone bond")
    axis /= lengths
    x, y = np.cross(axis, a - b), np.cross(axis, d - c)
    return np.degrees(np.arctan2((np.cross(x, y) * axis).sum(axis=1), (x * y).sum(axis=1)))


def score_structure(path: Path, antibody: Antibody) -> Scores:
    """Score the saved PDB at its exported precision, with H3 mapped to its VH sequence."""
    atoms = fastpdb.PDBFile.read(str(path)).get_structure(model=1)
    if not np.isfinite(atoms.coord).all() or set(atoms.chain_id) != {antibody.heavy, antibody.light}:
        raise InvalidStructure("Nonfinite coordinates or unexpected chains")
    # The writer numbers each chain from one. Missing backbone atoms would
    # shift the H3 indices or reduce the number of evaluated dihedrals.
    coords = atoms.coord.astype(np.float64).round(3)
    backbone = []
    for chain, length in ((antibody.heavy, antibody.heavy_length), (antibody.light, antibody.light_length)):
        chain_mask = atoms.chain_id == chain
        indices = [np.flatnonzero(chain_mask & (atoms.atom_name == atom)) for atom in ("N", "CA", "C")]
        if any(not np.array_equal(atoms.res_id[i], np.arange(1, length + 1)) for i in indices):
            raise InvalidStructure(f"Incomplete backbone for chain {chain}")
        backbone.append(tuple(coords[i] for i in indices))

    (_, vh, _), (_, vl, _) = backbone
    delta = vh.astype(np.float32)[:, None] - vl.astype(np.float32)
    separation = np.sqrt((delta**2).sum(axis=-1).min())
    centers = [ca.mean(axis=0) for ca in (vh, vl)]
    radii = [np.sqrt(((ca - center) ** 2).sum(axis=1).mean()) for ca, center in zip((vh, vl), centers, strict=True)]
    if min(radii) <= 0:
        raise InvalidStructure("Degenerate domain geometry")
    normalized = np.linalg.norm(centers[0] - centers[1]) / np.mean(radii)

    # All inter-residue pairs within 2 Å count, including bonded neighbors.
    i, j = cKDTree(atoms.coord).query_pairs(2.0, output_type="ndarray").T
    clashes = (atoms.chain_id[i] != atoms.chain_id[j]) | (atoms.res_id[i] != atoms.res_id[j])

    n, ca, c = backbone[0]
    h3 = np.array(antibody.h3)
    phi = _dihedral(c[h3 - 1], n[h3], ca[h3], c[h3])
    psi = _dihedral(n[h3], ca[h3], c[h3], n[h3 + 1])
    rows, cols = np.clip(np.floor((np.array([psi, phi]) + 180) / 4).astype(int), 0, 89)
    rama_outliers = rama_reference()[rows, cols] < 1

    omega = np.concatenate([_dihedral(ca[:-1], c[:-1], n[1:], ca[1:]) for n, ca, c in backbone])
    off_plane = np.minimum(np.abs(omega), 180 - np.abs(omega)) > 30
    return Scores(
        chain_sep=float(separation),
        normalized_hl_separation=float(normalized),
        n_clashes=int(clashes.sum()),
        n_residues=len(vh) + len(vl),
        h3_rama_outliers=int(rama_outliers.sum()),
        h3_length=len(h3),
        omega_outliers=int(off_plane.sum()),
        omega_evaluated=len(omega),
    )
