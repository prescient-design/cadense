import io
from typing import Optional

import Bio.PDB.Structure
import einops
import numpy as np
import torch
from Bio.PDB.Atom import Atom
from Bio.PDB.PDBParser import PDBParser
from loguru import logger
from tensordict import TensorDict

from cadense.extern.openfold.np import residue_constants
from cadense.io import chain_id_to_int

from ._read_filepath_or_buffer import read_filepath_or_buffer


def _mutate_mse_to_met(residue):
    assert residue.resname == "MSE"
    residue.resname = "MET"

    # Adjust atoms: remove SE and add S
    if "SE" in residue:
        se_atom = residue["SE"]
        s_atom = Atom(
            "SD", se_atom.coord, se_atom.bfactor, se_atom.occupancy, se_atom.altloc, "SD", se_atom.serial_number, "S"
        )
        residue.add(s_atom)
        residue.detach_child("SE")
    else:
        logger.warning(f"Warning: Residue {residue} does not have an 'SE' atom.")


def parse_pdb(
    filepath_or_buffer,
    chain_id_to_group: Optional[dict[str, int]] = None,
    mutate_mse_to_met: bool = True,
    drop_residues_with_missing_backbone_atoms: bool = True,
    drop_residues_with_no_known_atoms: bool = False,
) -> TensorDict:
    """Extract features from pdb file.

    The resulting TensorDict will have batch_size=(B, L)
    where B is the number of structures read in (presently only ever 1)
    and L is the number of residues whose coordinates are given
    in the structure file. This L may be smaller than the number
    of residues present in the molecule that was crystalized and
    may be smaller than the number of residues present in the biological
    system we care about (the full sequence of which we would need
    to create the appropriate sequence embeddings).

    Parameters
    ----------
    filepath_or_buffer: str, path object or file-like object
        A file-like object is an object with a `read()` method
        such as a file handle or `StringIO`

    chain_id_to_group: Optional[dict[str, int]]
        A mapping of chain ids to groups. If `None` then all chains
        are sorted by id, read and placed into group 0.

    mutate_mse_to_met: bool = True
        Mutate selenomethionine to methionine.

    drop_residues_with_missing_backbone_atoms: bool = True,
        Drop residues that do not contain {N, C, CA} atoms.
        NOTE these are dropped from the sequence as well.
        This is provided to partially match pyrosetta's behavior.
        However, we are not able to fully match pyrosetta behavior because there are
        NCAAs that are recognized by pyrosetta but which do not have all standard backbone atoms.

    drop_residues_with_no_known_atoms: bool = False,
        Drop residues that do not have any known atoms.
        The set of known atoms for each residue is defined in `residue_constants.RESTYPE_ATOM_WIDE_MASK`.
        NOTE this will drop all non-canonicals and these are dropped from the sequence as well.
        This is provided to allow matching pyrosetta's behavior (keeping non-canonicals).
    """
    pdb_string = read_filepath_or_buffer(filepath_or_buffer)
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("none", io.StringIO(pdb_string))

    models = list(structure.get_models())
    if len(models) != 1:
        logger.warning(f"Found {len(models)} models in PDB file. Using the first one.")
    model = models[0]

    if chain_id_to_group is None:
        chain_ids = sorted([c.id for c in model.get_chains()])
        chain_id_to_group = {c: 0 for c in chain_ids}

    try:
        features_by_chain = [
            _pdb_chain_to_atom_wide(
                structure,
                chain_id=c,
                chain_index=i,
                group_index=g,
                mutate_mse_to_met=mutate_mse_to_met,
                drop_residues_with_missing_backbone_atoms=drop_residues_with_missing_backbone_atoms,
                drop_residues_with_no_known_atoms=drop_residues_with_no_known_atoms,
            ).unsqueeze(0)
            for i, (c, g) in enumerate(chain_id_to_group.items())
        ]
    except ValueError as e:
        new_msg = f"Error parsing PDB file {filepath_or_buffer if len(str(filepath_or_buffer)) < 100 else filepath_or_buffer[:100]}: {e}"
        raise ValueError(new_msg) from e
    return torch.cat(features_by_chain, dim=1)


def _pdb_chain_to_atom_wide(
    structure: Bio.PDB.Structure.Structure,
    chain_id: str,
    chain_index: int = 0,
    group_index: int = 0,
    mutate_mse_to_met: bool = True,
    drop_residues_with_missing_backbone_atoms: bool = False,
    drop_residues_with_no_known_atoms: bool = True,
) -> TensorDict:
    models = list(structure.get_models())
    if len(models) != 1:
        logger.warning(f"Found {len(models)} models in PDB file. Using the first one.")
    model = models[0]

    if chain_id not in model:
        raise ValueError(f"Chain {chain_id} not found in structure")
    chain = model[chain_id]

    atom_wide_positions = []
    residue_type = []
    atom_wide_mask = []
    b_factors = []
    occupancies = []
    author_seq_id = []
    author_ins_code = []

    for res in chain:
        # explicitly skip some common hetatoms
        if res.resname in {"WAT", "HOH", "GOL", "CL"}:
            continue

        if mutate_mse_to_met and res.resname == "MSE":
            _mutate_mse_to_met(res)

        res_shortname = residue_constants.restype_3to1.get(res.resname, "X")
        restype_idx = residue_constants.restype_order.get(res_shortname, residue_constants.restype_num)
        pos = np.zeros((residue_constants.atom_type_num, 3))
        mask = np.zeros((residue_constants.atom_type_num,))
        res_b_factors = np.zeros((residue_constants.atom_type_num,))
        res_occupancies = np.zeros((residue_constants.atom_type_num,))

        atom_names = [atom.name for atom in res]

        if drop_residues_with_missing_backbone_atoms and not ({"N", "CA", "C"} <= set(atom_names)):
            logger.warning(f"dropping {res=} {res.resname=} from {chain_id=} {len(atom_names)=}, {atom_names=}")
            continue

        for atom in res:
            if res_shortname != "X" and atom.name in residue_constants.atom_types:
                # don't assign coords to unknown residues/atoms
                pos[residue_constants.atom_wide_order[atom.name]] = atom.coord
                mask[residue_constants.atom_wide_order[atom.name]] = 1.0
                res_b_factors[residue_constants.atom_wide_order[atom.name]] = atom.bfactor
                res_occupancies[residue_constants.atom_wide_order[atom.name]] = atom.occupancy

        # Since the addition of hydroxyl hydrogens, there are named atoms that will appear
        # in a structure file for a residue that we are not considering to be part of that
        # residue, namely HG is present in SER and we want that atom, but HG is also present
        # in LEU and we do do not want that atom. OpenFold's data_pipeline happily says "HG
        # is an atom name I recognize" and includes it for LEU even if other parts of
        # OpenFold's pipeline will look at HG and say "this shouldn't be here." So we will
        # interrupt the construction of the wide-atom- coordinate tensor to remove the atoms
        # that are read in for a residue type that doesn't contain them.
        may_be_present_mask = torch.tensor(residue_constants.RESTYPE_ATOM_WIDE_MASK[restype_idx])
        should_be_absent_mask = torch.logical_not(may_be_present_mask)
        mask[should_be_absent_mask] = False

        if drop_residues_with_no_known_atoms and np.sum(mask) < 0.5:
            logger.warning(f"dropping {res=} from {chain_id=} {len(atom_names)=}, {atom_names=}")
            # If no known atom positions are reported for the residue then skip it.
            continue

        residue_type.append(restype_idx)
        atom_wide_positions.append(pos)
        atom_wide_mask.append(mask)
        b_factors.append(res_b_factors)
        occupancies.append(res_occupancies)
        author_seq_id.append(res.id[1])
        author_ins_code.append(ord(res.id[2]))

    L = len(residue_type)
    # NOTE unlike in mmcif parsing we are not using any seqres info here
    residue_index = torch.masked.masked_tensor(torch.arange(L), torch.ones(L, dtype=torch.bool))

    chain_index_tensor = torch.masked.masked_tensor(
        torch.full((L,), chain_index, dtype=torch.int64), torch.ones(L, dtype=torch.bool)
    )
    # is_res_present = numpy.logical_not(numpy.isnan(numpy.array(author_seq_id)))
    author_seq_id = torch.masked.masked_tensor(
        torch.from_numpy(np.array(author_seq_id)), torch.ones(L, dtype=torch.bool)
    )
    author_ins_code = torch.masked.masked_tensor(
        torch.from_numpy(np.array(author_ins_code)), torch.ones(L, dtype=torch.bool)
    )
    group_index_tensor = torch.masked.masked_tensor(
        torch.full((L,), group_index, dtype=torch.int64), torch.ones(L, dtype=torch.bool)
    )

    if len(chain_id) > 8:
        raise ValueError(f"length of chain_id > 8: {chain_id=} {len(chain_id)=}")

    chain_id_tensor = torch.masked.masked_tensor(
        torch.full((L,), chain_id_to_int(chain_id), dtype=torch.int64), torch.ones(L, dtype=torch.bool)
    )

    residue_type = torch.masked.masked_tensor(
        torch.from_numpy(np.array(residue_type).astype(np.int64)), torch.ones(L, dtype=torch.bool)
    )
    atom_wide_mask = torch.from_numpy(np.array(atom_wide_mask) == 1.0)
    mask = einops.repeat(atom_wide_mask, "... -> ... 3").contiguous()
    xyz_atom_wide = torch.masked.masked_tensor(torch.from_numpy(np.array(atom_wide_positions).astype(np.float32)), mask)
    b_factors = torch.masked.masked_tensor(torch.from_numpy(np.array(b_factors).astype(np.float32)), atom_wide_mask)
    occupancies = torch.masked.masked_tensor(torch.from_numpy(np.array(occupancies).astype(np.float32)), atom_wide_mask)

    padding_mask: torch.BoolTensor = residue_type.get_mask()
    residue_type_unmasked: torch.Tensor = residue_type.get_data()  # type: ignore

    return TensorDict(
        {
            "residue_type": residue_type_unmasked,
            "padding_mask": padding_mask,
            "residue_index": residue_index,
            "chain_index": chain_index_tensor,
            "group_index": group_index_tensor,
            "chain_id": chain_id_tensor,
            "author_seq_id": author_seq_id,
            "author_ins_code": author_ins_code,
            "xyz_atom_wide": xyz_atom_wide,
            "b_factors": b_factors,
            "occupancies": occupancies,
        },
        batch_size=(L,),
        device=residue_type.device,
    )
