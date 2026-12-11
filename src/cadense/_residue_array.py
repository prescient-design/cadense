import io
import os
import string
from typing import Callable

import Bio
import biotite.structure
import einops
import fastpdb
import mdtraj
import mdtraj.core.element
import numpy as np
import torch
from Bio.PDB.StructureBuilder import StructureBuilder
from biotite.sequence import ProteinSequence
from biotite.structure import Atom, AtomArray
from biotite.structure.io import pdbx as pdbx
from jaxtyping import Bool, Float, Int64, jaxtyped
from tensordict import TensorDict, tensorclass
from torch import Tensor

from cadense.extern.openfold.np import residue_constants
from cadense.extern.openfold.np.residue_constants import (
    atom_types,
    atom_types_full_name,
    n_atom_wide,
    restype_1to3,
    restypes,
)
from cadense.io import chain_id_to_int, int_to_chain_id
from cadense.nn.functional import coordinates_to_dihedral, pad_sequence

from ._rigid import Rigid

if os.getenv("cadense_DISABLE_BEARTYPE", None) is not None:
    typechecker = None
else:
    from beartype import beartype as typechecker


@jaxtyped(typechecker=typechecker)
@tensorclass
class ResidueArray:
    residue_type: Int64[Tensor, "*B L"]
    residue_index: Int64[Tensor, "*B L"]  # [0,...,C-1] for each chain, ref _atom_site.label_seq_id
    chain_id: Int64[Tensor, "*B L"]
    chain_index: Int64[Tensor, "*B L"]
    padding_mask: Bool[Tensor, "*B L"]
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"]
    atom_wide_mask: Bool[Tensor, f"*B L {n_atom_wide}"]

    # optional
    author_seq_id: Int64[Tensor, "*B L"] | None = None
    author_ins_code: Int64[Tensor, "*B L"] | None = None
    occupancies: Float[Tensor, f"*B L {n_atom_wide}"] | None = None
    b_factors: Float[Tensor, f"*B L {n_atom_wide}"] | None = None

    @property
    def chain_id_list(self) -> list[str] | list[list[str]]:
        if self.ndim == 1:
            return [int_to_chain_id(c) for c in torch.unique_consecutive(self.chain_id[self.padding_mask]).tolist()]
        elif self.ndim == 2:
            return [
                [int_to_chain_id(c) for c in torch.unique_consecutive(b[m]).tolist()]
                for b, m in zip(self.chain_id, self.padding_mask)
            ]
        raise RuntimeError(f"Only one batch dimension is supported {self.chain_id.shape=}")

    @classmethod
    def zeros(cls, shape: tuple, device=None, dtype=None):
        residue_type = torch.zeros(shape, device=device, dtype=torch.int64)
        residue_index = torch.zeros(shape, device=device, dtype=torch.int64)

        chain_id = torch.zeros(shape, device=device, dtype=torch.int64)
        chain_index = torch.zeros(shape, device=device, dtype=torch.int64)
        padding_mask = torch.zeros(shape, device=device, dtype=bool)

        xyz_atom_wide = torch.zeros((*shape, n_atom_wide, 3), device=device, dtype=dtype)
        atom_wide_mask = torch.zeros((*shape, n_atom_wide), device=device, dtype=bool)

        author_seq_id = torch.zeros(shape, device=device, dtype=torch.int64)
        author_ins_code = torch.zeros(shape, device=device, dtype=torch.int64)

        occupancies = torch.zeros((*shape, n_atom_wide), device=device, dtype=dtype)
        b_factors = torch.zeros((*shape, n_atom_wide), device=device, dtype=dtype)

        return cls(
            residue_type=residue_type,
            residue_index=residue_index,
            chain_id=chain_id,
            chain_index=chain_index,
            padding_mask=padding_mask,
            xyz_atom_wide=xyz_atom_wide,
            atom_wide_mask=atom_wide_mask,
            author_seq_id=author_seq_id,
            author_ins_code=author_ins_code,
            occupancies=occupancies,
            b_factors=b_factors,
            batch_size=shape,
            device=device,
        )

    @classmethod
    def from_sequence(
        cls,
        sequence: str,
        chain_id: str = "A",
        chain_index: int = 0,
        device=None,
        dtype=None,
        idealize_backbone: bool = False,
    ):
        L = len(sequence)
        shape = (L,)

        residue_type = _sequence_to_residue_type_tensor(sequence, device=device)
        residue_index = torch.arange(L, device=device)

        chain_id = torch.full(shape, chain_id_to_int(chain_id), device=device)
        chain_index = torch.full(shape, chain_index, device=device)

        padding_mask = torch.ones(shape, device=device, dtype=bool)

        xyz_atom_wide = torch.zeros((*shape, n_atom_wide, 3), device=device, dtype=dtype)
        atom_wide_mask = torch.zeros((*shape, n_atom_wide), device=device, dtype=bool)

        if idealize_backbone:
            # Fill backbone atoms (N, CA, C, CB in atom-wide slots 0..3) with ideal per-residue
            # positions so a sequence-only ProteinBBT has bb_mask=True. The carbonyl O (slot 4)
            # and sidechains stay masked; those torsions get noised/sampled downstream.
            from ._bbt_utils import make_backbone_default_atom_positions

            ideal = make_backbone_default_atom_positions()  # MaskedTensor [20, 4, 3] (N, CA, C, CB)
            ideal_xyz = ideal.get_data().to(device=residue_type.device, dtype=xyz_atom_wide.dtype)
            ideal_present = ideal.get_mask().all(dim=-1).to(device=residue_type.device)  # [20, 4]
            canonical = residue_type < 20  # non-canonical (e.g. X == 20) stay masked out
            rt = residue_type.clamp(max=19)  # avoid out-of-range gather for non-canonical residues
            xyz_atom_wide[..., :4, :] = ideal_xyz[rt]
            # GLY has no CB -> ideal mask is [T, T, T, F], so its bb-atom count stays correct.
            atom_wide_mask[..., :4] = ideal_present[rt] & canonical.unsqueeze(-1)

        if idealize_backbone:
            # 1-based residue numbering so PDB output loads; else every residue -> resnum 0.
            author_seq_id = torch.arange(1, L + 1, device=device, dtype=torch.int64)
        else:
            author_seq_id = torch.zeros(shape, device=device, dtype=torch.int64)
        author_ins_code = torch.full(shape, ord(" "), device=device, dtype=torch.int64)

        occupancies = torch.ones((*shape, n_atom_wide), device=device, dtype=dtype)
        b_factors = torch.zeros((*shape, n_atom_wide), device=device, dtype=dtype)

        return cls(
            residue_type=residue_type,
            residue_index=residue_index,
            chain_id=chain_id,
            chain_index=chain_index,
            padding_mask=padding_mask,
            xyz_atom_wide=xyz_atom_wide,
            atom_wide_mask=atom_wide_mask,
            author_seq_id=author_seq_id,
            author_ins_code=author_ins_code,
            occupancies=occupancies,
            b_factors=b_factors,
            batch_size=shape,
            device=device,
        )

    @classmethod
    def from_chain_sequences(
        cls, chain_sequences: dict[str, str], device=None, dtype=None, idealize_backbone: bool = False
    ):
        chains = [
            cls.from_sequence(
                seq, chain_id=c, chain_index=i, device=device, dtype=dtype, idealize_backbone=idealize_backbone
            )
            for i, (c, seq) in enumerate(chain_sequences.items())
        ]
        return torch.cat(chains, dim=0)

    @classmethod
    def from_atom_array(
        cls,
        array: AtomArray,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        use_label_seq_id: bool = False,
        device=None,
        dtype=None,
    ):
        features = atom_array_to_atom_wide(
            array,
            mutate_mse_to_met=mutate_mse_to_met,
            take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
            use_label_seq_id=use_label_seq_id,
            device=device,
            dtype=dtype,
        )
        return cls(**features, batch_size=features.batch_size)

    @classmethod
    def from_pdb(
        cls,
        path,
        model: int = 1,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        device=None,
        dtype=None,
    ):
        file = fastpdb.PDBFile.read(path)
        array = file.get_structure(model=model, extra_fields=["b_factor", "occupancy"])
        return cls.from_atom_array(
            array,
            mutate_mse_to_met=mutate_mse_to_met,
            take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
            use_label_seq_id=False,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_pdb_gz(
        cls,
        path,
        model: int = 1,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        device=None,
        dtype=None,
    ):
        """Read a PDB file from a gzip-compressed file using Bio.PDB parser."""
        import gzip
        from pathlib import Path

        from Bio.PDB.PDBParser import PDBParser

        # Make sure we have a Path object
        path = Path(path) if not isinstance(path, Path) else path

        try:
            # Use Bio.PDB's parser which handles gzipped files well
            parser = PDBParser(QUIET=True)
            with gzip.open(path, "rt") as f:
                structure = parser.get_structure("none", f)

            # Extract the model we want
            models = list(structure.get_models())
            if len(models) < model:
                raise ValueError(f"Requested model {model} but file only has {len(models)} models")

            selected_model = models[model - 1]  # Bio.PDB uses 0-based indexing

            # Convert to a format compatible with your existing from_atom_array method
            # First, collect all atoms from the model
            atoms = []
            for chain in selected_model:
                for residue in chain:
                    if residue.resname in {"WAT", "HOH"}:  # Skip water molecules
                        continue

                    for atom in residue:
                        atoms.append(
                            {
                                "name": atom.name,
                                "coord": atom.coord,
                                "element": atom.element,
                                "chain_id": chain.id,
                                "residue_name": residue.resname,
                                "residue_id": residue.id[1],
                                "b_factor": getattr(atom, "bfactor", 0.0),
                                "occupancy": getattr(atom, "occupancy", 1.0),
                            }
                        )

            # Create an AtomArray from the collected atoms
            from biotite.structure import AtomArray

            atom_array = AtomArray(len(atoms))

            # Fill the atom array with data
            atom_array.coord = np.array([atom["coord"] for atom in atoms])
            atom_array.atom_name = np.array([atom["name"] for atom in atoms])
            atom_array.element = np.array([atom["element"] for atom in atoms])
            atom_array.chain_id = np.array([atom["chain_id"] for atom in atoms])
            atom_array.res_name = np.array([atom["residue_name"] for atom in atoms])
            atom_array.res_id = np.array([atom["residue_id"] for atom in atoms], dtype=np.int32)

            # Set additional annotations
            atom_array.set_annotation("b_factor", np.array([atom["b_factor"] for atom in atoms]))
            atom_array.set_annotation("occupancy", np.array([atom["occupancy"] for atom in atoms]))

            # Set hetero flag (assuming all non-waters are hetero=False for simplicity)
            atom_array.hetero = np.zeros(len(atoms), dtype=bool)

            # Set insertion code (assuming empty for simplicity)
            atom_array.ins_code = np.array([""] * len(atoms))

            # Return using the existing from_atom_array method
            return cls.from_atom_array(
                atom_array,
                mutate_mse_to_met=mutate_mse_to_met,
                take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
                use_label_seq_id=False,
                device=device,
                dtype=dtype,
            )

        except Exception as e:
            raise ValueError(f"Error reading {path}: {str(e)}") from e

    @classmethod
    def from_mmcif(
        cls,
        path,
        model: int = 1,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        use_seqres: bool = False,
        device=None,
        dtype=None,
    ):
        file = pdbx.CIFFile.read(path)
        return cls._from_cif(
            file,
            model=model,
            mutate_mse_to_met=mutate_mse_to_met,
            take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
            use_seqres=use_seqres,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_bcif(
        cls,
        path,
        model: int = 1,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        use_seqres: bool = False,
        device=None,
        dtype=None,
    ):
        file = pdbx.BinaryCIFFile.read(path)
        return cls._from_cif(
            file,
            model=model,
            mutate_mse_to_met=mutate_mse_to_met,
            take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
            use_seqres=use_seqres,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def _from_cif(
        cls,
        file: pdbx.CIFFile | pdbx.BinaryCIFFile,
        model: int = 1,
        mutate_mse_to_met: bool = True,
        take_non_canonical_backbone_atoms: bool = True,
        use_seqres: bool = False,
        device=None,
        dtype=None,
    ):
        array = pdbx.get_structure(
            file, model=model, extra_fields=["b_factor", "occupancy", "label_seq_id"], use_author_fields=True
        )

        p = cls.from_atom_array(
            array,
            mutate_mse_to_met=mutate_mse_to_met,
            take_non_canonical_backbone_atoms=take_non_canonical_backbone_atoms,
            use_label_seq_id=True,
            device=device,
            dtype=dtype,
        )

        if use_seqres:
            # make sure we construct chains in same order as in atom records
            chain_ids = [int_to_chain_id(c) for c in torch.unique_consecutive(p.chain_id).tolist()]
            sequences = pdbx.get_sequence(file)
            p_seqres = ResidueArray.from_chain_sequences(
                {c: str(sequences[c]) for c in chain_ids if isinstance(sequences[c], ProteinSequence)}
            )

            index_mapping = {
                (c, i): j for j, (c, i) in enumerate(zip(p_seqres.chain_id.tolist(), p_seqres.residue_index.tolist()))
            }
            indices = [index_mapping[(c, i)] for c, i in zip(p.chain_id.tolist(), p.residue_index.tolist())]

            # check index consistency
            for field in ["residue_type", "residue_index", "chain_id", "chain_index"]:
                if not torch.equal(getattr(p_seqres, field)[indices], getattr(p, field)):
                    raise RuntimeError(f"seqres indices not consistent for {field}")

            # fill in info from atom records
            p_seqres[indices] = p

            return p_seqres
        else:
            return p

    def to_pdb(self, f):
        assert self.ndim == 1

        array = self.to_atom_array()
        file = fastpdb.PDBFile()
        file.set_structure(array)
        file.write(f)

    def to_pdb_string(self) -> str | list[str]:
        if self.ndim == 1:
            buffer = io.StringIO()
            self.to_pdb(buffer)
            return buffer.getvalue()
        elif self.ndim == 2:
            return [p.to_pdb_string() for p in self]
        else:
            raise RuntimeError(f"{self.ndim=} not supported")

    def to_atom_array(self) -> AtomArray:
        assert self.ndim == 1
        return atom_wide_to_atom_array(
            residue_type=self.residue_type,
            chain_id=self.chain_id,
            author_seq_id=self.author_seq_id,
            author_ins_code=self.author_ins_code,
            xyz_atom_wide=self.xyz_atom_wide,
            atom_wide_mask=self.atom_wide_mask,
            b_factors=self.b_factors,
            occupancies=self.occupancies,
        )

    def to_backbone_dihedrals(self) -> tuple[Float[Tensor, "*B L 3"], Bool[Tensor, "*B L 3"]]:
        return atom_wide_to_backbone_dihedrals(
            xyz_atom_wide=self.xyz_atom_wide,
            mask=self.atom_wide_mask,
            residue_index=self.residue_index,
            chain_index=self.chain_index,
        )

    def to_biopython_structure(self) -> Bio.PDB.Structure.Structure:
        assert self.ndim == 1
        return atom_wide_to_biopython_structure(
            residue_type=self.residue_type,
            xyz_atom_wide=self.xyz_atom_wide,
            atom_wide_mask=self.atom_wide_mask,
            author_seq_id=self.author_seq_id,
            author_ins_code=self.author_ins_code,
            chain_id=self.chain_id,
            occupancies=self.occupancies,
            b_factors=self.b_factors,
        )

    def to_local_torsions(self):
        positions = torch.masked.as_masked_tensor(
            self.xyz_atom_wide, einops.repeat(self.atom_wide_mask, "... -> ... 3")
        )
        return atom_wide_to_local_torsions(residue_type=self.residue_type, positions=positions)

    def to_trajectory(self):
        return atom_wide_to_trajectory(
            residue_type=self.residue_type,
            author_seq_id=self.author_seq_id,
            chain_id=self.chain_id,
            xyz_atom_wide=self.xyz_atom_wide,
            atom_wide_mask=self.atom_wide_mask,
        )

    @classmethod
    def from_trajectory(cls, trajectory, dtype=None, device=None):
        features = trajectory_to_atom_wide(trajectory=trajectory, dtype=dtype, device=device)

        author_ins_code = torch.full(features["residue_type"].shape, ord(" "), device=device)
        padding_mask = torch.ones(features["residue_type"].shape, dtype=bool, device=device)

        return cls(
            residue_type=features["residue_type"],
            residue_index=features["residue_index"],
            author_seq_id=features["author_seq_id"],
            author_ins_code=author_ins_code,
            chain_id=features["chain_id"],
            chain_index=features["chain_index"],
            padding_mask=padding_mask,
            xyz_atom_wide=features["xyz_atom_wide"],
            atom_wide_mask=features["atom_wide_mask"],
        )

    def chain_mask(self, chains: str | list[str] | list[list[str]]) -> Bool[Tensor, "*B L"]:
        return chain_mask(self.chain_id, chains)

    def crop(self, mask: Bool[Tensor, "*B L"], target_length: int | None = None):
        assert mask.ndim == self.ndim

        if mask.ndim == 1:
            return self[mask]
        elif mask.ndim == 2:
            # apply mask to each batch element
            cropped = [p[m][None] for p, m in zip(self, mask)]

            if target_length is None:
                target_length = mask.sum(dim=-1).max().item()

            cropped = pad_sequence(cropped, target_length=target_length, dim=1)

            return cropped
        else:
            raise RuntimeError(f"Only one batch dimension is supported {self.shape=}")

    def kabsch(
        self,
        target: "ResidueArray",
        residue_selector: Callable[["ResidueArray"], Tensor] | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
    ) -> Rigid:
        if atom_wide_indices is None:
            atom_wide_indices = [1]  # [CA]

        n_atom = len(atom_wide_indices)

        if residue_selector is None:

            def _all_selector(p: "ResidueArray", annotations=None):
                return torch.ones_like(p.chain_id, dtype=bool)

            residue_selector = _all_selector

        selection = residue_selector(self, annotations=annotations)

        x = einops.rearrange(self.xyz_atom_wide[..., atom_wide_indices, :], "b l n d -> b (l n) d")
        x_mask = einops.rearrange(self.atom_wide_mask[..., atom_wide_indices], "b l n -> b (l n)")

        y = einops.rearrange(target.xyz_atom_wide[..., atom_wide_indices, :], "b l n d -> b (l n) d")
        y_mask = einops.rearrange(target.atom_wide_mask[..., atom_wide_indices], "b l n -> b (l n)")

        weights = x_mask & y_mask
        weights = weights & einops.repeat(selection, f"b l -> b (l {n_atom})")
        weights = weights & einops.repeat(self.padding_mask, f"b l -> b (l {n_atom})")

        T = Rigid.kabsch(y, x, weights=weights)

        return T

    def rmsd(
        self,
        target: "ResidueArray",
        residue_selector: Callable[["ResidueArray"], Tensor] | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
        align: bool = False,
    ):
        assert self.ndim == 2
        B, L = self.shape
        assert (B, L) == target.shape

        if align:
            target = target.align_to(
                self, residue_selector=residue_selector, atom_wide_indices=atom_wide_indices, annotations=annotations
            )

        if atom_wide_indices is None:
            atom_wide_indices = [1]  # [CA]

        if residue_selector is None:

            def _all_selector(p: "ResidueArray", annotations=None):
                return torch.ones_like(p.chain_id, dtype=bool)

            residue_selector = _all_selector

        selection = residue_selector(self, annotations=annotations)

        x = self.xyz_atom_wide[..., atom_wide_indices, :]
        x_mask = self.atom_wide_mask[..., atom_wide_indices]

        y = target.xyz_atom_wide[..., atom_wide_indices, :]
        y_mask = target.atom_wide_mask[..., atom_wide_indices]

        mask = (x_mask & y_mask) & selection[..., None]
        batch_indices, res_indices, atom_indices = torch.nonzero(mask, as_tuple=True)

        # FIXME take into account 180 degree symmetry
        delta2 = (
            (x[batch_indices, res_indices, atom_indices] - y[batch_indices, res_indices, atom_indices])
            .pow(2)
            .sum(dim=-1)
        )

        rmsd = torch.zeros(B, dtype=x.dtype, device=x.device)
        rmsd = torch.scatter_reduce(
            rmsd, dim=0, index=batch_indices, src=delta2, include_self=False, reduce="mean"
        ).sqrt()

        return rmsd

    def align_to(
        self,
        target: "ResidueArray",
        residue_selector: Callable[["ResidueArray"], Tensor] | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
    ) -> "ResidueArray":
        T = self.kabsch(
            target, residue_selector=residue_selector, atom_wide_indices=atom_wide_indices, annotations=annotations
        )
        return self.clone().set("xyz_atom_wide", T(self.xyz_atom_wide))


def _atom_wide_to_phi(
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"],
    mask: Bool[Tensor, f"*B L {n_atom_wide}"],
    residue_index: Int64[Tensor, "*B L"],
    chain_index: Int64[Tensor, "*B L"],
):
    chain_boundary_mask = torch.cat(
        [torch.zeros_like(chain_index[..., :1], dtype=torch.bool), torch.diff(chain_index, n=1, dim=-1) == 0], dim=-1
    )

    chain_break_mask = torch.cat(
        [torch.zeros_like(residue_index[..., :1], dtype=torch.bool), torch.diff(residue_index, n=1, dim=-1) == 1],
        dim=-1,
    )

    (input, mask) = (
        torch.stack(
            [
                x[..., :-1, 2, :],  # C(i-1)
                x[..., 1:, 0, :],  # N(i)
                x[..., 1:, 1, :],  # CA(i)
                x[..., 1:, 2, :],  # C(i)
            ],
            dim=-2,
        )
        for x in (xyz_atom_wide, mask[..., None])
    )  # [..., L, 4, 3]

    mask = mask.squeeze(-1).all(dim=-1)  # [..., L]

    angles = coordinates_to_dihedral(input)
    nan_tensor = torch.full_like(angles[..., :1], float("nan"))
    false_tensor = torch.zeros_like(mask[..., :1])

    angles = torch.cat([nan_tensor, angles], dim=-1)
    mask = torch.cat([false_tensor, mask], dim=-1)
    mask = mask & chain_boundary_mask & chain_break_mask

    return angles, mask


def _atom_wide_to_psi(
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"],
    mask: Bool[Tensor, f"*B L {n_atom_wide}"],
    residue_index: Int64[Tensor, "*B L"],
    chain_index: Int64[Tensor, "*B L"],
):
    chain_boundary_mask = torch.cat(
        [torch.diff(chain_index, n=1, dim=-1) == 0, torch.zeros_like(chain_index[..., :1], dtype=torch.bool)], dim=-1
    )

    chain_break_mask = torch.cat(
        [torch.diff(residue_index, n=1, dim=-1) == 1, torch.zeros_like(residue_index[..., :1], dtype=torch.bool)],
        dim=-1,
    )

    (input, mask) = (
        torch.stack(
            [
                x[..., :-1, 0, :],  # N(i)
                x[..., :-1, 1, :],  # CA(i)
                x[..., :-1, 2, :],  # C(i)
                x[..., 1:, 0, :],  # N(i+1)
            ],
            dim=-2,
        )
        for x in (xyz_atom_wide, mask[..., None])
    )  # [..., L, 4, 3]

    mask = mask.squeeze(-1).all(dim=-1)  # [..., L]

    angles = coordinates_to_dihedral(input)
    nan_tensor = torch.full_like(angles[..., :1], float("nan"))
    false_tensor = torch.zeros_like(mask[..., :1])

    angles = torch.cat([angles, nan_tensor], dim=-1)
    mask = torch.cat([mask, false_tensor], dim=-1)
    mask = mask & chain_boundary_mask & chain_break_mask

    return angles, mask


def _atom_wide_to_omega(
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"],
    mask: Bool[Tensor, f"*B L {n_atom_wide}"],
    residue_index: Int64[Tensor, "*B L"],
    chain_index: Int64[Tensor, "*B L"],
):
    chain_boundary_mask = torch.cat(
        [torch.diff(chain_index, n=1, dim=-1) == 0, torch.zeros_like(chain_index[..., :1], dtype=torch.bool)], dim=-1
    )

    chain_break_mask = torch.cat(
        [torch.diff(residue_index, n=1, dim=-1) == 1, torch.zeros_like(residue_index[..., :1], dtype=torch.bool)],
        dim=-1,
    )

    (input, mask) = (
        torch.stack(
            [
                x[..., :-1, 1, :],  # CA(i)
                x[..., :-1, 2, :],  # C(i)
                x[..., 1:, 0, :],  # N(i+1)
                x[..., 1:, 1, :],  # CA(i+1)
            ],
            dim=-2,
        )
        for x in (xyz_atom_wide, mask[..., None])
    )  # [..., L, 4, 3]

    mask = mask.squeeze(-1).all(dim=-1)  # [..., L]

    angles = coordinates_to_dihedral(input)
    nan_tensor = torch.full_like(angles[..., :1], float("nan"))
    false_tensor = torch.zeros_like(mask[..., :1])

    angles = torch.cat([angles, nan_tensor], dim=-1)
    mask = torch.cat([mask, false_tensor], dim=-1)
    mask = mask & chain_boundary_mask & chain_break_mask

    return angles, mask


@jaxtyped(typechecker=typechecker)
def atom_wide_to_backbone_dihedrals(
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"],
    mask: Bool[Tensor, f"*B L {n_atom_wide}"],
    residue_index: Int64[Tensor, "*B L"] | None = None,
    chain_index: Int64[Tensor, "*B L"] | None = None,
) -> tuple[Float[Tensor, "*B L 3"], Bool[Tensor, "*B L 3"]]:
    """Compute Backbone dihedral angles (phi, psi, omega) from the atom-wise coordinates.

    Parameters
    ----------
    xyz_atom_wide: Float[Tensor, f"*B L {n_atom_wide} 3"]
        tensor of the atom-wise coordinates
    mask: Bool[Tensor, f"*B L {n_atom_wide}"]
        boolean tensor indicating which atoms are present
    residue_index: Int64[Tensor, "*B L"] | None = None,
        Optional tensor specifying the index of each residue along its chain.
        If supplied this is used to mask dihedrals that cross a chain break.
    chain_index: Int64[Tensor, "*B L"] | None = None
        Optional tensor specifying the chain index of each residue.
        If supplied this is used to mask dihedrals that cross a chain boundary.

    Returns
    -------
    dihedrals: Float[Tensor, "*B L 3"]
        tensor of the dihedral angles (phi, psi, omega)
    dihedrals_mask: Bool[Tensor, "*B L 3"]]
        boolean tensor indicating which dihedrals are present
    """
    assert xyz_atom_wide.ndim >= 3
    L = xyz_atom_wide.shape[-3]

    if residue_index is None:
        residue_index = torch.arange(L).expand(*xyz_atom_wide.shape[:-3], -1)  # [..., L]

    if chain_index is None:
        chain_index = torch.zeros_like(xyz_atom_wide[..., :, 0, 0], dtype=torch.int64)  # [..., L]

    phi, phi_mask = _atom_wide_to_phi(xyz_atom_wide, mask, residue_index=residue_index, chain_index=chain_index)
    psi, psi_mask = _atom_wide_to_psi(xyz_atom_wide, mask, residue_index=residue_index, chain_index=chain_index)
    omega, omega_mask = _atom_wide_to_omega(xyz_atom_wide, mask, residue_index=residue_index, chain_index=chain_index)

    dihedrals = torch.stack([phi, psi, omega], dim=-1)
    dihedrals_mask = torch.stack([phi_mask, psi_mask, omega_mask], dim=-1)

    return dihedrals, dihedrals_mask


@jaxtyped(typechecker=typechecker)
def atom_wide_to_biopython_structure(
    residue_type: Int64[Tensor, " L"],
    xyz_atom_wide: Float[Tensor, f"L {n_atom_wide} 3"],
    atom_wide_mask: Bool[Tensor, f"L {n_atom_wide}"],
    *,
    author_seq_id: Int64[Tensor, "*B L"] | None = None,
    author_ins_code: Int64[Tensor, " L"] | None = None,
    chain_id: Int64[Tensor, " L"] | None = None,
    occupancies: Float[Tensor, f"L {n_atom_wide}"] | None = None,
    b_factors: Float[Tensor, f"L {n_atom_wide}"] | None = None,
) -> Bio.PDB.Structure.Structure:
    """Convert a structure represented in atom-wide format into a biopython Structure object."""
    L = residue_type.shape[0]

    if author_seq_id is None:
        author_seq_id = torch.arange(L, device=residue_type.device)
    if author_ins_code is None:
        author_ins_code = torch.full_like(residue_type, ord(" "))
    if chain_id is None:
        chain_id = torch.full_like(residue_type, chain_id_to_int(" "))
    if occupancies is None:
        occupancies = torch.ones(xyz_atom_wide.shape[:2], dtype=torch.float32)
    if b_factors is None:
        b_factors = torch.zeros(xyz_atom_wide.shape[:2], dtype=torch.float32)

    builder = StructureBuilder()
    count_line = 0
    builder.init_structure("")
    curr_chain = None
    builder.init_model(0, 1)
    builder.init_seg("    ")
    for i in range(L):
        if chain_id[i] != curr_chain:
            builder.init_chain(int_to_chain_id(chain_id[i].item()))
            curr_chain = chain_id[i]
        builder.init_residue(
            resname=restype_1to3[restypes[residue_type[i]]],
            field=" ",
            resseq=author_seq_id[i],
            icode=chr(author_ins_code[i]),
        )
        for j in range(xyz_atom_wide.shape[1]):
            if atom_wide_mask[i, j].item():
                builder.set_line_counter(count_line)
                builder.init_atom(
                    name=atom_types[j],
                    coord=tuple(xyz_atom_wide[i, j, :]),
                    b_factor=b_factors[i, j],
                    occupancy=occupancies[i, j],
                    altloc=" ",
                    fullname=atom_types_full_name[j],
                    element=atom_types_full_name[j][1],  # won't work for two-letter atom names, e.g. "CA  " for calcium
                )
                count_line += 1
    return builder.get_structure()


def atom_wide_to_oxygen_torsion(
    residue_type: torch.Tensor, positions: torch.masked.MaskedTensor
) -> torch.masked.MaskedTensor:
    reference_atom_indices = (0, 1, 2, 4)  # [N, Ca, C, O]
    coords = positions[..., reference_atom_indices, :]  # [..., 4, 3]

    # in original equifold codebase residue_constants.py is modified by replacing
    # ey=atom_positions["CA"] - atom_positions["N"], # original
    # with ey=atom_positions["N"] - atom_positions["CA"]
    # on construction of rigid transformation matrices on line 1151
    # instead of this we keep original frames and add pi here
    # angle gets defined by [N, Ca, C, O] but psi frame is defined differently so we need to adjust
    psi_o = coordinates_to_dihedral(coords) + torch.pi

    return psi_o


def atom_wide_to_chi_torsion(
    residue_type: torch.Tensor, positions: torch.masked.MaskedTensor, chi_index: int
) -> torch.masked.MaskedTensor:
    if not 0 <= chi_index < 4:
        raise ValueError(f"{chi_index=} must be between 0 and 3")
    device = residue_type.device

    chi_angles_mask = torch.tensor(residue_constants.chi_angles_mask, device=device) == 1.0
    chi_angles_atom_indices = torch.from_numpy(residue_constants.chi_angles_atom_indices).to(device)

    # NOTE this indexing does NOT work if residue_type is a MaskedTensor
    residue_mask = chi_angles_mask[residue_type, chi_index]  # mask for residues which have chi1 defined

    # NOTE for residues without the corresponding chi this maps to [0,0,0,0]
    # these coordinates will be masked out using residue_mask
    index = einops.repeat(chi_angles_atom_indices[residue_type, chi_index], "... -> ... 3")

    coords = torch.gather(positions.get_data(), dim=-2, index=index)  # [...,4,3]
    coords_mask = torch.gather(positions.get_mask(), dim=-2, index=index)  # [...,4,3]

    # takes into account chi missing because of residue identity and missing atoms
    overall_mask = einops.repeat(residue_mask, "... -> ... 4 3") & coords_mask

    chi = coordinates_to_dihedral(torch.masked.masked_tensor(coords, overall_mask))

    return chi


def atom_wide_to_local_torsions(
    residue_type: torch.Tensor, positions: torch.masked.MaskedTensor
) -> tuple[torch.Tensor, torch.BoolTensor]:
    # get mask for non canonical amino acids e.g. residue_type >= 20
    non_canonical_mask = residue_type < 20

    # set non canonical amino acids to alanine so we can index residue_constants
    # NOTE these positions will be automatically masked out because alanine has no torsions
    residue_type = torch.where(non_canonical_mask, residue_type, 0)

    psi_o = atom_wide_to_oxygen_torsion(residue_type, positions)
    chi1 = atom_wide_to_chi_torsion(residue_type, positions, 0)
    chi2 = atom_wide_to_chi_torsion(residue_type, positions, 1)
    chi3 = atom_wide_to_chi_torsion(residue_type, positions, 2)
    chi4 = atom_wide_to_chi_torsion(residue_type, positions, 3)

    torsion = torch.stack([x.get_data() for x in [psi_o, chi1, chi2, chi3, chi4]], dim=-1)
    torsion_mask = torch.stack([x.get_mask() for x in [psi_o, chi1, chi2, chi3, chi4]], dim=-1)

    return torsion, torsion_mask


def _atom_wide_chain_to_pdb_string(
    residue_type: torch.Tensor,
    residue_index: torch.Tensor,
    res_ins_code: torch.Tensor,
    xyz_atom_wide: torch.masked.MaskedTensor,
    chain: str,
    occupancies: torch.masked.MaskedTensor,
    b_factors: torch.masked.MaskedTensor,
):
    pdb_lines = []
    mask_residue_index, mask_atom_index = xyz_atom_wide.get_mask().all(dim=-1).nonzero(as_tuple=True)

    residue_type_flat = residue_type[mask_residue_index]
    residue_index_flat = residue_index[mask_residue_index]
    residue_ins_code_flat = res_ins_code[mask_residue_index]
    atom_positions_flat = xyz_atom_wide[mask_residue_index, mask_atom_index]
    occ_flat = occupancies[mask_residue_index, mask_atom_index]
    b_fac_flat = b_factors[mask_residue_index, mask_atom_index]

    for i, (res_type, res_idx, res_ins_code, atom_idx, pos, occ, b_fac) in enumerate(
        zip(
            residue_type_flat,
            residue_index_flat,
            residue_ins_code_flat,
            mask_atom_index,
            atom_positions_flat.get_data(),
            occ_flat.get_data(),
            b_fac_flat.get_data(),
        )
    ):
        record_type = "ATOM"
        res_name_1 = residue_constants.restypes_with_x[res_type]
        res_name_3 = residue_constants.restype_1to3.get(res_name_1, "UNK")
        atom_name = residue_constants.atom_types[atom_idx]
        alt_loc = ""
        insertion_code = chr(res_ins_code)
        occupancy = occ.item()
        element = atom_name[0]  # Protein supports only C, N, O, S, this works.
        charge = ""
        b_factor = b_fac.item()

        atom_line = (
            f"{record_type:<6}{i:>5} {atom_name:<4}{alt_loc:>1}"
            f"{res_name_3:>3} {chain:>1}"
            f"{res_idx:>4}{insertion_code:>1}   "
            f"{pos[0]:>8.3f}{pos[1]:>8.3f}{pos[2]:>8.3f}"
            f"{occupancy:>6.2f}{b_factor:>6.2f}          "
            f"{element:>2}{charge:>2}"
        )
        pdb_lines.append(atom_line)
    chain_end = "TER"
    chain_termination_line = f"{chain_end:<6}"
    pdb_lines.append(chain_termination_line)

    return str.join("\n", pdb_lines)


def atom_wide_to_pdb_string(
    residue_type: torch.Tensor,
    residue_index: torch.masked.MaskedTensor,
    xyz_atom_wide: torch.masked.MaskedTensor,
    *,
    residue_ins_code: torch.masked.MaskedTensor | None = None,
    chain_index: torch.masked.MaskedTensor | None = None,
    chain_ids: list[str] | None = None,
    res_chain_ids: torch.masked.MaskedTensor | None = None,
    occupancies: torch.masked.MaskedTensor | None = None,
    b_factors: torch.masked.MaskedTensor | None = None,
) -> str:
    """Write atom_wide features to a string containing pdb ATOM records.

    Parameters
    ----------
    residue_type: torch.Tensor
        Shape (L,)
    residue_index: torch.Tensor
        Shape (L,)
    xyz_atom_wide: torch.masked.MaskedTensor -- the coordinates of the atoms we are writing out
        Shape (L, residue_constants.n_atom_wide, 3)
    residue_ins_code
        Shape (L,)
        The insertion code that the structure author used for each residue in the sequence
        represented as the integer ord(x) for the character x (e.g. 32 for " ", 65 for "A").
        If not provided, then the insertion code of ord(" ") will be used for everything.
    chain_index -- an integer assigned to each residue
        corresponding to the chain id provided in the chain_ids list.
        Shape (L,).
        Mutually exclusive with res_chain_ids but one of the two must be provided.
    chain_ids -- the character associated with each chain index.
        If not provided, then ["A", "B", ...] will be used instead. Ignored
        if res_chain_ids is provided.
    res_chain_ids -- the ord of the chain ID for each residue;
        Shape (L,).
        Mututally exclusive with chain_index but one of the two must be provided.
    occupancies
        Shape (L, residue_constants.n_atom_wide)
        the per-atom occupancies
    b_factors
        Shape (L, residue_constants.n_atom_wide)
        the per-atom B factors.

    where `L` is the number of residues.

    Returns
    -------
    pdb_string: str
    """
    assert residue_type.ndim == 1

    mask = residue_index.get_mask()
    residue_type = residue_type[mask]  # to remove padding region

    def mask_or_none(x, make_regular_tensor=True):
        return None if x is None else (x.get_data()[mask] if make_regular_tensor else x[mask])

    xyz_atom_wide = xyz_atom_wide[mask]
    residue_index = mask_or_none(residue_index)
    residue_ins_code = mask_or_none(residue_ins_code)
    chain_index = mask_or_none(chain_index)
    res_chain_ids = mask_or_none(res_chain_ids)
    occupancies = mask_or_none(occupancies, False)
    b_factors = mask_or_none(b_factors, False)

    if residue_ins_code is None:
        residue_ins_code = torch.full_like(residue_type, ord(" "))
    if occupancies is None:
        occupancies = torch.masked.MaskedTensor(
            torch.ones(xyz_atom_wide.shape[:2], dtype=torch.float32), torch.all(xyz_atom_wide.get_mask(), dim=2)
        )
    if b_factors is None:
        b_factors = torch.masked.MaskedTensor(
            torch.zeros(xyz_atom_wide.shape[:2], dtype=torch.float32), torch.all(xyz_atom_wide.get_mask(), dim=2)
        )

    if chain_index is not None:
        assert res_chain_ids is None
        chain_indices = chain_index.unique()
        num_chains = chain_indices.numel()
        if chain_ids is not None:
            if len(chain_ids) != num_chains:
                raise RuntimeError(f"({len(chain_ids)=}) != ({num_chains=})")
        else:
            chain_ids = list(string.ascii_uppercase[:num_chains])
        res_chain_ids = chain_index  # torch.tensor([ord(chain_ids[i]) for i in chain_index])
    elif res_chain_ids is not None:
        assert chain_index is None
        chain_indices = res_chain_ids.unique()
        chain_ids = [int_to_chain_id(x.item()) for x in chain_indices]
    else:
        assert res_chain_ids is not None or chain_index is not None

    pdb_lines = []
    for i, c in zip(chain_indices, chain_ids):
        mask = res_chain_ids == i
        pdb_chain = _atom_wide_chain_to_pdb_string(
            residue_type[mask],
            residue_index[mask],
            residue_ins_code[mask],
            xyz_atom_wide[mask],
            c,
            occupancies[mask],
            b_factors[mask],
        )
        pdb_lines.append(pdb_chain)

    pdb_lines.append("END")

    return str.join("\n", pdb_lines)


def _sequence_to_residue_type_tensor(sequence: str, device=None) -> Int64[Tensor, " L"]:
    return torch.tensor([residue_constants.restype_order_with_x[aa] for aa in sequence], device=device)


@jaxtyped(typechecker=typechecker)
def atom_array_to_atom_wide(
    array: AtomArray,
    mutate_mse_to_met: bool = True,
    take_non_canonical_backbone_atoms: bool = True,
    use_label_seq_id: bool = False,
    device=None,
    dtype=None,
) -> TensorDict:
    # we only handle amino acids
    aa_mask = np.isin(array.res_name, biotite.structure.info.amino_acid_names())
    array = array[aa_mask]

    if mutate_mse_to_met:
        array = _mutate_mse_to_met(array)

    chains = biotite.structure.get_chains(array).tolist()
    chain_ids = list(map(chain_id_to_int, chains))

    residue_starts = biotite.structure.get_residue_starts(array)
    L = len(residue_starts)

    # residue index of chain start for every residue
    chain_starts = biotite.structure.get_residue_positions(
        array, biotite.structure.get_chain_starts_for(array, residue_starts)
    )

    if use_label_seq_id:
        assert "label_seq_id" in array.get_annotation_categories()
        label_seq_id = torch.from_numpy(array.label_seq_id.astype(int)[residue_starts])
        residue_index = label_seq_id - 1  # adjust to zero based indexing
    else:
        # residue_index goes from [0, ..., C-1] for each chain
        residue_index = torch.tensor(
            biotite.structure.get_residue_positions(array, residue_starts) - chain_starts, device=device
        )

    chain_index = torch.tensor(biotite.structure.get_chain_positions(array, residue_starts), device=device)

    chain_id = torch.tensor(chain_ids)[chain_index]

    author_seq_id = torch.tensor(array.res_id[residue_starts], device=device)
    author_ins_code = torch.tensor(
        [ord(str(s)) if len(s) > 0 else ord(" ") for s in array.ins_code[residue_starts]],
        device=device,
    )

    residue_type = torch.tensor(
        [
            residue_constants.restype_order.get(
                residue_constants.restype_3to1.get(str(name), "X"),
                residue_constants.restype_num,
            )
            for name in array.res_name[residue_starts]
        ],
        device=device,
    )
    padding_mask = torch.ones_like(residue_type, dtype=bool)

    # residue index of each atom
    residue_positions = torch.tensor(
        biotite.structure.get_residue_positions(array, np.arange(len(array))),
        device=device,
    )

    # check which atoms we actually know about
    known_atom_mask = np.any(np.array([array.atom_name == name for name in residue_constants.atom_types]), axis=0)

    # now filter down to just the known atoms
    array = array[known_atom_mask]
    residue_positions = residue_positions[known_atom_mask]

    atom_wide_idx = torch.tensor(
        [residue_constants.atom_wide_order[str(name)] for name in array.atom_name],
        device=device,
    )

    xyz_atom_wide = torch.zeros(L, n_atom_wide, 3, dtype=dtype, device=device)
    xyz_atom_wide.index_put_(
        (residue_positions, atom_wide_idx),
        torch.as_tensor(array.coord, dtype=xyz_atom_wide.dtype, device=device),
    )

    atom_wide_mask = torch.zeros(L, n_atom_wide, dtype=bool, device=device)
    atom_wide_mask.index_put_((residue_positions, atom_wide_idx), torch.tensor(True, device=device))

    # Since the addition of hydroxyl hydrogens, there are named atoms that will appear
    # in a structure file for a residue that we are not considering to be part of that
    # residue, namely HG is present in SER and we want that atom, but HG is also present
    # in LEU and we do do not want that atom. OpenFold's data_pipeline happily says "HG
    # is an atom name I recognize" and includes it for LEU even if other parts of
    # OpenFold's pipeline will look at HG and say "this shouldn't be here." So we will
    # interrupt the construction of the wide-atom- coordinate tensor to remove the atoms
    # that are read in for a residue type that doesn't contain them.
    restype_atom_wide_mask = torch.as_tensor(
        (residue_constants.RESTYPE_ATOM_WIDE_MASK > 0.0), dtype=bool, device=device
    )

    # take backbone atoms from ncaa
    if take_non_canonical_backbone_atoms:
        x_atom_wide_mask = torch.tensor(
            [1 if name in {"N", "CA", "C"} else 0 for name in residue_constants.atom_types], dtype=bool, device=device
        )
        restype_atom_wide_mask = torch.cat([restype_atom_wide_mask[:20, :], x_atom_wide_mask[None, :]], dim=0)

    may_be_present_mask = restype_atom_wide_mask[residue_type]

    atom_wide_mask = atom_wide_mask & may_be_present_mask
    xyz_atom_wide[~atom_wide_mask] = 0.0  # zero out positions we don't want

    if "b_factor" in array.get_annotation_categories():
        b_factors = torch.zeros(L, n_atom_wide, dtype=dtype, device=device)
        b_factors.index_put_(
            (residue_positions, atom_wide_idx),
            torch.tensor(array.b_factor, dtype=b_factors.dtype, device=device),
        )
        b_factors[~atom_wide_mask] = 0.0  # zero out positions we don't want
    else:
        b_factors = None

    if "occupancy" in array.get_annotation_categories():
        occupancies = torch.zeros(L, n_atom_wide, dtype=dtype, device=device)
        occupancies.index_put_(
            (residue_positions, atom_wide_idx),
            torch.tensor(array.occupancy, dtype=occupancies.dtype, device=device),
        )
        occupancies[~atom_wide_mask] = 0.0  # zero out positions we don't want
    else:
        occupancies = None

    features = TensorDict(
        {
            "residue_type": residue_type,
            "padding_mask": padding_mask,
            "residue_index": residue_index,
            "chain_index": chain_index,
            "chain_id": chain_id,
            "author_seq_id": author_seq_id,
            "author_ins_code": author_ins_code,
            "xyz_atom_wide": xyz_atom_wide,
            "atom_wide_mask": atom_wide_mask,
            "b_factors": b_factors,
            "occupancies": occupancies,
        },
        batch_size=(L,),
        device=residue_type.device,
    )

    return features


@jaxtyped(typechecker=typechecker)
def atom_wide_to_atom_array(
    residue_type: Int64[Tensor, " L"],
    chain_id: Int64[Tensor, " L"],
    author_seq_id: Int64[Tensor, " L"],
    author_ins_code: Int64[Tensor, " L"],
    xyz_atom_wide: Float[Tensor, f"L {n_atom_wide} 3"],
    atom_wide_mask: Bool[Tensor, f"L {n_atom_wide}"],
    b_factors: Float[Tensor, f"L {n_atom_wide}"] | None = None,
    occupancies: Float[Tensor, f"L {n_atom_wide}"] | None = None,
) -> AtomArray:
    L, W = atom_wide_mask.nonzero(as_tuple=True)

    residue_type_flat = residue_type[L]

    chain_id_flat = chain_id[L]
    chain_id_flat = [int_to_chain_id(c.item()) for c in chain_id_flat]

    author_seq_id_flat = author_seq_id[L]
    author_ins_code_flat = [chr(ins.item()).strip() for ins in author_ins_code[L]]

    atom_pos_flat = xyz_atom_wide[L, W]

    if b_factors is not None:
        b_factors_flat = b_factors[L, W]
    else:
        b_factors_flat = torch.zeros(residue_type_flat.shape, dtype=xyz_atom_wide.dtype, device=xyz_atom_wide.device)

    if occupancies is not None:
        occupancies_flat = occupancies[L, W]
    else:
        occupancies_flat = torch.ones(residue_type_flat.shape, dtype=xyz_atom_wide.dtype, device=xyz_atom_wide.device)

    # NOTE this loop is slow
    atoms = []
    for (
        residue_type_i,
        chain_id_i,
        author_seq_id_i,
        author_ins_code_i,
        atom_pos_i,
        atom_idx_i,
        b_factor_i,
        occupancy_i,
    ) in zip(
        residue_type_flat.cpu().numpy(),
        chain_id_flat,
        author_seq_id_flat.cpu().numpy(),
        author_ins_code_flat,
        atom_pos_flat.cpu().numpy(),
        W.cpu().numpy(),
        b_factors_flat.cpu().numpy(),
        occupancies_flat.cpu().numpy(),
    ):
        res_name_1 = residue_constants.restypes_with_x[residue_type_i]
        res_name_3 = residue_constants.restype_1to3.get(res_name_1, "UNK")
        atom_name = residue_constants.atom_types[atom_idx_i]
        element = atom_name[0]  # Protein supports only C, N, O, S, this works.

        atoms.append(
            Atom(
                atom_pos_i,
                chain_id=chain_id_i,
                res_id=author_seq_id_i.item(),
                ins_code=author_ins_code_i,
                res_name=res_name_3,
                hetero=False,
                atom_name=atom_name,
                element=element,
                b_factor=b_factor_i.item(),
                occupancy=occupancy_i.item(),
            )
        )

    array = biotite.structure.array(atoms)
    return array


@jaxtyped(typechecker=typechecker)
def atom_wide_to_mdtraj_topology(
    residue_type: Int64[Tensor, " L"],
    author_seq_id: Int64[Tensor, " L"],
    chain_id: Int64[Tensor, " L"],
    xyz_atom_wide: Float[Tensor, "L W 3"],
    atom_wide_mask: Bool[Tensor, "L W"],
) -> mdtraj.Topology:
    topology = mdtraj.Topology()

    # NOTE we need to construct chain -> residue -> atom nested structure

    L, W = atom_wide_mask.nonzero(as_tuple=True)
    residue_type_flat = residue_type[L]
    residue_index_flat = author_seq_id[L]
    chain_id_flat = chain_id[L]
    xyz_atom_wide_flat = xyz_atom_wide[L, W]

    chain = None
    residue = None
    chain_id_cur = None
    residue_index_cur = None

    for residue_type_i, residue_index_i, chain_id_i, atom_idx_i, atom_pos_i in zip(
        residue_type_flat, residue_index_flat, chain_id_flat, W, xyz_atom_wide_flat
    ):
        res_name_1 = residue_constants.restypes_with_x[residue_type_i]
        res_name_3 = residue_constants.restype_1to3.get(res_name_1, "UNK")
        atom_name = residue_constants.atom_types[atom_idx_i]
        element = mdtraj.core.element.Element.getBySymbol(atom_name[0])  # Protein supports only C, N, O, S, this works.

        if chain_id_i != chain_id_cur:
            chain_id_str = int_to_chain_id(chain_id_i.item())
            chain = topology.add_chain(chain_id_str)
            chain_id_cur = chain_id_i

        if residue_index_i != residue_index_cur:
            residue = topology.add_residue(
                res_name_3,
                chain,
                residue_index_i.item(),
            )
            residue_index_cur = residue_index_i

        _ = topology.add_atom(atom_name, element, residue)

    return topology


def mdtraj_topology_to_atom_wide(topology: mdtraj.Topology, device=None):
    atom_wide_index_res = []
    atom_wide_index_atom = []
    residue_type = []
    chain_index = []
    chain_id = []
    atom_index = []
    author_seq_id = []
    residue_index = []

    cur_chain = None
    cur_chain_start_res = None
    for res in topology.residues:
        if not res.is_protein:
            continue

        if res.chain != cur_chain:
            cur_chain = res.chain
            cur_chain_start_res = res

        for atom in res.atoms:
            if atom.name not in residue_constants.atom_order:
                continue

            atom_index.append(atom.index)
            atom_wide_index_res.append(res.index)
            atom_wide_index_atom.append(residue_constants.atom_order[atom.name])

        residue_type_i = residue_constants.restype_order.get(
            residue_constants.restype_3to1.get(res.name, "X"), residue_constants.restype_num
        )

        chain_index_i = res.chain.index
        chain_id_i = res.chain.chain_id if res.chain.chain_id is not None else string.ascii_uppercase[chain_index_i]
        chain_id_i = chain_id_to_int(chain_id_i)

        residue_type.append(residue_type_i)
        chain_index.append(chain_index_i)
        chain_id.append(chain_id_i)
        author_seq_id.append(res.resSeq)
        residue_index.append(res.index - cur_chain_start_res.index)

    atom_index = torch.tensor(atom_index)
    atom_wide_index_res = torch.tensor(atom_wide_index_res)
    atom_wide_index_atom = torch.tensor(atom_wide_index_atom)

    residue_type = torch.tensor(residue_type, device=device)
    residue_index = torch.tensor(residue_index, device=device)
    chain_index = torch.tensor(chain_index, device=device)
    chain_id = torch.tensor(chain_id, device=device)
    author_seq_id = torch.tensor(author_seq_id, device=device)

    L = residue_type.shape[0]

    atom_wide_mask = torch.zeros(L, n_atom_wide, 3)
    atom_wide_mask[atom_wide_index_res, atom_wide_index_atom, :] = True

    features = {
        "residue_type": residue_type,
        "residue_index": residue_index,
        "author_seq_id": author_seq_id,
        "chain_index": chain_index,
        "chain_id": chain_id,
        "atom_wide_mask": atom_wide_mask,
        "atom_index": atom_index,
    }
    return features


def atom_wide_to_trajectory(
    residue_type: Int64[Tensor, "T L"],
    author_seq_id: Int64[Tensor, "T L"],
    chain_id: Float[Tensor, "T L"],
    xyz_atom_wide: Float[Tensor, "T L W 3"],
    atom_wide_mask: Bool[Tensor, "T L W"],
) -> mdtraj.Trajectory:
    topology = atom_wide_to_mdtraj_topology(
        residue_type[0], author_seq_id[0], chain_id[0], xyz_atom_wide[0], atom_wide_mask[0]
    )
    # NOTE we assume topology stays fixed

    xyz = xyz_atom_wide[atom_wide_mask] / 10  # convert from angstroms to nanometers

    trajectory = mdtraj.Trajectory(xyz, topology=topology)

    return trajectory


def trajectory_to_atom_wide(trajectory: mdtraj.Trajectory, dtype=None, device=None):
    topology_features = mdtraj_topology_to_atom_wide(trajectory.topology)
    atom_wide_mask = topology_features["atom_wide_mask"]
    atom_index = topology_features["atom_index"]
    L = topology_features["residue_type"].shape[0]

    atom_wide_index_res, atom_wide_index_atom = atom_wide_mask.all(dim=-1).nonzero(as_tuple=True)

    atom_wide = torch.zeros(trajectory.n_frames, L, n_atom_wide, 3, dtype=dtype, device=device)
    atom_wide_mask = torch.zeros(trajectory.n_frames, L, n_atom_wide, dtype=bool, device=device)

    atom_wide[:, atom_wide_index_res, atom_wide_index_atom, :] = (
        torch.from_numpy(trajectory.xyz)[:, atom_index, :] * 10
    )  # convert from nm to A
    atom_wide_mask[:, atom_wide_index_res, atom_wide_index_atom] = True

    features = {
        "residue_type": topology_features["residue_type"][None].expand(trajectory.n_frames, L),
        "residue_index": topology_features["residue_index"][None].expand(trajectory.n_frames, L),
        "author_seq_id": topology_features["author_seq_id"][None].expand(trajectory.n_frames, L),
        "chain_index": topology_features["chain_index"][None].expand(trajectory.n_frames, L),
        "chain_id": topology_features["chain_id"][None].expand(trajectory.n_frames, L),
        "xyz_atom_wide": atom_wide,
        "atom_wide_mask": atom_wide_mask,
    }
    return TensorDict(features, batch_size=(trajectory.n_frames, L), device=atom_wide.device)


def _mutate_mse_to_met(array: AtomArray) -> AtomArray:
    array = array.copy()
    is_mse = array.res_name == "MSE"
    is_mse_selenium = is_mse & (array.atom_name == "SE")
    array.res_name[is_mse] = "MET"
    array.atom_name[is_mse_selenium] = "SD"
    array.element[is_mse_selenium] = "S"
    array.hetero[is_mse_selenium] = False
    return array


@jaxtyped(typechecker=typechecker)
def _chain_mask(chain_id: Int64[Tensor, " L"], chains: list[str]) -> Bool[Tensor, " L"]:
    mask = torch.zeros_like(chain_id, dtype=bool)
    for c in chains:
        mask = mask | (chain_id == chain_id_to_int(c))
    return mask


@jaxtyped(typechecker=typechecker)
def chain_mask(chain_id: Int64[Tensor, "*B L"], chains: str | list[str] | list[list[str]]) -> Bool[Tensor, "*B L"]:
    # handle passing single chain
    if isinstance(chains, str):
        chains = [chains]

    if chain_id.ndim == 1:
        return _chain_mask(chain_id, chains)
    elif chain_id.ndim == 2:
        B = chain_id.shape[0]

        # handle passing single list
        # repeat along batch
        if not isinstance(chains[0], list):
            chains = [chains] * B

        assert len(chains) == B, f"{len(chains)=} does not match batch size {B=}"

        return torch.stack([_chain_mask(chain_id_i, chains_i) for chain_id_i, chains_i in zip(chain_id, chains)], dim=0)

    raise RuntimeError(f"Only one batch dimension is supported {chain_id.shape=}")
