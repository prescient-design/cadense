import collections
import functools
import itertools
from typing import Optional

import einops
import torch

from cadense.extern.openfold.np import residue_constants
from cadense.extern.openfold.np.residue_constants import restypes_with_x
from cadense.geometry import matrix_to_quaternion, quaternion_mean, quaternion_to_matrix
from cadense.nn.functional import identity_matrix, weighted_scatter_mean

from ._rigid import Rigid

bbt_n_torsions = 5


default_atom_positions_key = collections.namedtuple("default_atom_positions_key", ["residue_index", "frame_index"])
default_atom_positions_value = collections.namedtuple("default_atom_positions_value", ["atom_names", "atom_positions"])

_CHI_PI_PERIODIC = torch.Tensor(residue_constants.chi_pi_periodic)
_OXYGEN_PI_PERIODIC = torch.zeros(_CHI_PI_PERIODIC.shape[0], 1)
_TORSIONS_PI_PERIODIC = torch.concat([_OXYGEN_PI_PERIODIC, _CHI_PI_PERIODIC], dim=-1).bool()


@functools.cache
def get_bbt_rigid_group_default_frames() -> Rigid:
    """Create rigid transformations for o, and chi1-chi4 rigid groups.

    Returns
    -------
    T: Rigid
        Shape [restype_with_x_num, bbt_n_torsions]
    """
    # o, chi1, chi2, chi3, chi4
    GROUP_INDICES = (3, 4, 5, 6, 7)

    # [restype_with_x_num, bbt_n_torsions, 4, 4]
    frames = torch.from_numpy(residue_constants.restype_rigid_group_default_frame)[:, GROUP_INDICES]
    r = frames[:, :, :3, :3]
    x = frames[:, :, :3, -1]
    return Rigid(x, r, batch_size=(residue_constants.restype_with_x_num, bbt_n_torsions))


def _rotation_x(phi: torch.Tensor) -> torch.Tensor:
    """Generate a rotation matrix for a rotation by angle phi around the x-axis."""
    cos = torch.cos(phi)
    sin = torch.sin(phi)

    ones = torch.ones_like(cos)
    zeros = torch.zeros_like(cos)

    R = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cos, sin], dim=-1),
            torch.stack([zeros, -sin, cos], dim=-1),
        ],
        dim=-1,
    )
    return R


def _rigid_rotation_x(phi: torch.Tensor) -> Rigid:
    r = _rotation_x(phi)
    t = torch.zeros(
        (*phi.shape, 3),
        device=phi.device,
        dtype=phi.dtype,
        requires_grad=phi.requires_grad,
    )
    return Rigid(t, r, batch_size=(*phi.shape,))


def _bbt_to_global_frames_impl(
    bb_frames: Rigid,
    bb_mask: torch.Tensor,
    group_frames: Rigid,
    torsions: torch.Tensor,
    torsions_mask: torch.BoolTensor,
    default_frames: Rigid,
) -> tuple[Rigid, torch.Tensor]:
    bb_global = group_frames.compose(bb_frames)
    psi_o, chi1, chi2, chi3, chi4 = torsions.unbind(dim=-1)
    psi_o_mask, chi1_mask, chi2_mask, chi3_mask, chi4_mask = torsions_mask.unbind(dim=-1)

    T_o_local = _rigid_rotation_x(psi_o)
    T_chi1_local = _rigid_rotation_x(chi1)
    T_chi2_local = _rigid_rotation_x(chi2)
    T_chi3_local = _rigid_rotation_x(chi3)
    T_chi4_local = _rigid_rotation_x(chi4)

    o_mask = bb_mask & psi_o_mask
    chi1_mask = bb_mask & chi1_mask
    chi2_mask = chi1_mask & chi2_mask
    chi3_mask = chi2_mask & chi3_mask
    chi4_mask = chi3_mask & chi4_mask

    otobb, chi1tobb, chi2tochi1, chi3tochi2, chi4tochi3 = torch.unbind(default_frames, dim=-1)

    T_o = bb_global.compose(otobb).compose(T_o_local)
    T_chi1 = bb_global.compose(chi1tobb).compose(T_chi1_local)
    T_chi2 = T_chi1.compose(chi2tochi1).compose(T_chi2_local)
    T_chi3 = T_chi2.compose(chi3tochi2).compose(T_chi3_local)
    T_chi4 = T_chi3.compose(chi4tochi3).compose(T_chi4_local)

    global_frame = torch.stack([bb_global, T_o, T_chi1, T_chi2, T_chi3, T_chi4], dim=-1)
    global_frame_mask = torch.stack([bb_mask, o_mask, chi1_mask, chi2_mask, chi3_mask, chi4_mask], dim=-1)

    return global_frame, global_frame_mask


def bbt_to_global_frames(
    residue_type: torch.Tensor,
    bb_frames: Rigid,
    bb_mask: torch.Tensor,
    group_frames: Rigid,
    torsions: torch.Tensor,
    torsions_mask: torch.BoolTensor,
) -> tuple[Rigid, torch.Tensor]:
    default_frames = get_bbt_rigid_group_default_frames().to(dtype=bb_frames.t.dtype, device=bb_frames.t.device)[
        residue_type
    ]

    return _bbt_to_global_frames_impl(
        bb_frames=bb_frames,
        bb_mask=bb_mask,
        group_frames=group_frames,
        torsions=torsions,
        torsions_mask=torsions_mask,
        default_frames=default_frames,
    )


def global_frames_to_atom_wide(
    residue_type: torch.Tensor, global_frames: Rigid, global_frames_mask: Rigid
) -> tuple[torch.Tensor, torch.Tensor]:
    default_atom_positions = make_default_atom_positions_tensor().to(residue_type.device)[
        residue_type
    ]  # [..., 6, 8, 3]

    positions_grouped_by_frame = global_frames.unsqueeze(-1)(default_atom_positions.get_data())  # [..., 6, 8, 3]
    mask = einops.repeat(global_frames_mask, "... -> ... 8") & default_atom_positions.get_mask().all(
        dim=-1
    )  # [..., 6, 8]

    positions = positions_grouped_by_frame[mask]  # [N_atom, 3]

    atom_wide_idx = (
        make_default_atom_positions_atom_wide_index_tensor().to(residue_type.device)[residue_type][mask].get_data()
    )  # [N_atom, 3]

    indices = mask.nonzero(as_tuple=True)[:-2]

    atom_wide = torch.zeros(*residue_type.shape, residue_constants.n_atom_wide, 3, device=residue_type.device)
    atom_wide_mask = torch.zeros(
        *residue_type.shape, residue_constants.n_atom_wide, 3, device=residue_type.device, dtype=torch.bool
    )
    # FIXME replace with out of place scatter to allow grad to flow properly
    # TO DO: when torch-2.2.0 + python 3.11 + pyg_lib are all availalbe for mac,
    # then revert to *indices unpacking which is flagged as invalid syntax in python 3.10
    # print("len(indices)", len(indices))
    if len(indices) == 1:
        atom_wide[indices[0], atom_wide_idx, :] = positions
        atom_wide_mask[indices[0], atom_wide_idx, :] = True
    elif len(indices) == 2:
        atom_wide[indices[0], indices[1], atom_wide_idx, :] = positions
        atom_wide_mask[indices[0], indices[1], atom_wide_idx, :] = True
    else:
        raise ValueError("Unexpected indices shape")

    return atom_wide, atom_wide_mask


def _make_com_translations(t: torch.Tensor, com_group: torch.Tensor, weights: torch.Tensor):
    t_mean = weighted_scatter_mean(t, group=com_group, weights=weights)
    t_mean_gathered = torch.gather(t_mean, dim=-2, index=einops.repeat(com_group, "... -> ... 3"))
    return t_mean_gathered


def make_com_rigids(input: Rigid, com_group: torch.Tensor, weights: torch.Tensor) -> tuple[Rigid, Rigid]:
    t_com = _make_com_translations(input.t, com_group, weights)
    r_com = identity_matrix(3, input.batch_size, dtype=t_com.dtype, device=t_com.device)

    return Rigid(input.t - t_com, input.r, batch_size=input.batch_size), Rigid(
        t_com, r_com, batch_size=input.batch_size
    )


def residue_type_to_ideal_torsions_mask(residue_type: torch.Tensor):
    # TODO: move this just once?
    chi_angles_ideal_mask = (torch.tensor(residue_constants.chi_angles_mask).to(residue_type.device) == 1.0)[
        residue_type
    ]
    psi_o_ideal_mask = torch.ones(*residue_type.shape, 1, device=residue_type.device, dtype=bool)
    return torch.cat([psi_o_ideal_mask, chi_angles_ideal_mask], dim=-1)


def backbone_positions_to_frames(
    residue_type: torch.Tensor, positions: torch.masked.MaskedTensor
) -> tuple[Rigid, torch.Tensor]:
    """Calculate backbone frames from backbone coordinates.

    Parameters
    ----------
    residue_type: torch.Tensor
        Shape: (*, L)
    positions: torch.masked.MaskedTensor
        Shape: (*, L, 4, 3)

    Returns
    -------
    bb_frames: Rigid
        Backbone frames. Shape (*).
    bb_mask: torch.Tensor
        Mask indicating if all atoms in frame are present in `positions`. Shape (*).

    Notes
    -----
    This invokes Kabsch which reads from the masked-out values of the positions tensor,
    so they should be a non-NaN, non-inifinity value, e.g. zero.
    """
    assert positions.shape[-2:] == (4, 3)
    assert residue_type.shape == positions.shape[:-2]

    # get mask for non canonical amino acids e.g. residue_type >= 20
    non_canonical_mask = residue_type < 20

    # set non canonical amino acids to alanine so we can index the default atom positions tensor
    # NOTE these positions will be masked out
    residue_type = torch.where(non_canonical_mask, residue_type, 0)

    # get default backbone atom positions
    bb_default_positions = make_backbone_default_atom_positions()[residue_type]

    # no missing bb_atoms
    bb_mask = positions.get_mask().all(dim=-1).sum(dim=-1) == bb_default_positions.get_mask().all(dim=-1).sum(dim=-1)

    # mask non canonical residues
    bb_mask = bb_mask & non_canonical_mask

    bb_frames = Rigid.kabsch(
        positions.get_data(),
        bb_default_positions.get_data().to(dtype=positions.dtype),
        weights=positions.get_mask().all(dim=-1),
    )

    return bb_frames, bb_mask


@functools.cache
def make_default_atom_positions_dict() -> dict[default_atom_positions_key, default_atom_positions_value]:
    """Create dictionary with default atom positions data.

    Returns
    -------
    frame_to_atoms: dict[default_atom_positions_key, default_atom_positions_value]

    key is named tuple of (residue_index, frame_index).
    value is named tuple of (atom_names, atom_positions).
    frame_index is in [0, 6) and corresponds to bb, o, chi1, chi2, chi3, chi4.
    atom_positions have Shape (NAtom,3) where NAtom is the number of atoms in the frame.
    """
    # bb, o, chi1, chi2, chi3, chi4
    GROUP_INDICES = [0, 3, 4, 5, 6, 7]  # refers to group_index in residue_constants.rigid_group_atom_positions
    out: dict[default_atom_positions_key, default_atom_positions_value] = {}
    for resname, resdata in residue_constants.rigid_group_atom_positions.items():
        residue_index = residue_constants.resname_to_idx[resname]

        for k, g in itertools.groupby(resdata, key=lambda x: x[1]):
            g = list(g)
            frame_index = GROUP_INDICES.index(k)
            atom_names = [x[0] for x in g]
            default_atom_coordinates = [x[2] for x in g]
            k = default_atom_positions_key(residue_index=residue_index, frame_index=frame_index)
            v = default_atom_positions_value(
                atom_names=atom_names, atom_positions=torch.tensor(default_atom_coordinates, dtype=torch.float32)
            )
            out[k] = v

    return out


@functools.cache
def make_default_atom_positions_tensor() -> torch.masked.MaskedTensor:
    """Create masked tensor holding default atom positions for each residue/frame.

    Returns
    -------
    frame6_atom8: torch.masked.MaskedTensor
        Shape [N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME, 3] == [20, 6, 8, 3]
    """
    frame_to_default_atom_positions = make_default_atom_positions_dict()
    N_RESIDUE_TYPES = 20
    N_FRAMES = 6  # bb, 0, chi1, chi2, chi3, chi4
    MAX_N_ATOMS_PER_FRAME = max(v[1].shape[0] for _, v in frame_to_default_atom_positions.items())
    atom_positions = torch.zeros(N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME, 3)
    atom_positions_mask = torch.zeros(N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME, 3, dtype=torch.bool)
    for (i, j), (_, default_atom_positions) in frame_to_default_atom_positions.items():
        n_atoms = default_atom_positions.shape[0]
        atom_positions[i, j, :n_atoms, :] = default_atom_positions
        atom_positions_mask[i, j, :n_atoms, :] = True

    return torch.masked.masked_tensor(atom_positions, atom_positions_mask)


@functools.cache
def make_default_atom_positions_atom_wide_index_tensor() -> torch.masked.MaskedTensor:
    """Create masked tensor holding the atom_wide index for each residue/frame.

    Returns
    -------
    atom_index: torch.masked.MaskedTensor
        Shape [N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME] == [20, 6, 8]
    """
    frame_to_default_atom_positions = make_default_atom_positions_dict()
    N_RESIDUE_TYPES = 20
    N_FRAMES = 6  # bb, 0, chi1, chi2, chi3, chi4
    MAX_N_ATOMS_PER_FRAME = max(v[1].shape[0] for _, v in frame_to_default_atom_positions.items())
    atom_index = torch.zeros(N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME, dtype=torch.int64)
    atom_index_mask = torch.zeros(N_RESIDUE_TYPES, N_FRAMES, MAX_N_ATOMS_PER_FRAME, dtype=torch.bool)
    for (i, j), (atom_names, _) in frame_to_default_atom_positions.items():
        n_atoms = len(atom_names)
        atom_index[i, j, :n_atoms] = torch.tensor([residue_constants.atom_wide_order[n] for n in atom_names])
        atom_index_mask[i, j, :n_atoms] = True

    return torch.masked.masked_tensor(atom_index, atom_index_mask)


@functools.cache
def make_backbone_default_atom_positions() -> torch.masked.MaskedTensor:
    """Create masked tensor holding default atom positions for backbone frame.

    Returns
    -------
    atom_positions: torch.masked.MaskedTensor
        Shape [N_RESIDUE_TYPES, MAX_N_BACKBONE_ATOMS, 3] == [20, 4, 3]

    """
    default_atom_positions = make_default_atom_positions_tensor()
    return default_atom_positions[:, 0, :4, :]


def get_pi_periodicity_mask(residue_types: torch.masked.MaskedTensor | torch.Tensor) -> torch.Tensor:
    """Given residue types, return a mask indicating which torsion angles are pi-periodic.

    By "pi-periodic", we mean that incrementing the given torsion angle by pi has no effect on
    the structure.

    If `residue_types` is a `MaskedTensor`, all entries in the output tensor where the
    correspondng input mask entry is `False` will also be set to `False`.

    Parameters
    ----------
    residue_types
        Integer Tensor or MaskedTensor of shape [B, L].

    Returns
    -------
        Boolean Tensor of shape [B, L, 5].
    """
    torsions_pi_periodic = _TORSIONS_PI_PERIODIC.to(residue_types.device)

    if isinstance(residue_types, torch.masked.MaskedTensor):
        residue_types_data = residue_types.get_data()
        residue_types_data[~residue_types.get_mask()] = 0

        return torsions_pi_periodic[residue_types_data]
    else:
        return torsions_pi_periodic[residue_types]


def res_type_tensor_to_string(res_type_tensor: torch.Tensor, restypes: Optional[list[str]] = None):
    if restypes is None:
        restypes = restypes_with_x

    if res_type_tensor.ndim != 1:
        raise ValueError(f"{res_type_tensor.ndim=} != 1")

    return "".join([restypes[i] for i in res_type_tensor])
