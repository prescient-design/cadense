from functools import partial

import einops
import torch
from torch.nn import functional as F

from cadense import ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics
from cadense.extern.openfold.np.residue_constants import (
    get_between_res_bond_angles_data,
    get_between_res_bond_lengths_data,
    get_bond_angles_data,
    get_bond_lengths_data,
    get_clash_exclusion_indices,
    get_van_der_waals_data,
    n_atom_wide,
)
from cadense.geometry import center_angle, wrapped_normal_unnormalized_log_density

from ._grad import get_protein_bbt_grad
from ._guidance import GuidanceModule

# default sigma noise for loss functions. naively changing default values may adversely affect optimization.
DEFAULT_SIGMA_NOISE = 0.1


def get_intra_residue_bond_lengths_loss(pt, atom_wide_data, atom_wide_mask, sigma_noise=DEFAULT_SIGMA_NOISE):
    """Compute loss for intra-residue bond lengths violation.

    Parameters
    ----------
    pt : ProteinBBT
        ProteinBBT instance
    atom_wide_data : torch.Tensor
        Shape (B, L, naw, 3)
    atom_wide_mask : torch.Tensor
        Shape (B, L, naw, 3)
    sigma_noise : float, optional
        sigma to be combined with literature std, by default 0.05.
        naively setting this 0.0 may adversely affect optimization.

    Returns
    -------
    torch.Tensor
        Loss
    """
    residue_type = pt.residue_type
    device = residue_type.device
    dtype = atom_wide_data.dtype

    bond_lengths_i1, bond_lengths_i2, bond_lengths_target, bond_lengths_std, bond_lengths_mask = [
        x.to(device) for x in get_bond_lengths_data()
    ]
    bond_lengths_target, bond_lengths_std, bond_lengths_mask = (
        bond_lengths_target.to(dtype),
        bond_lengths_std.to(dtype),
        bond_lengths_mask.to(dtype),
    )

    bond_atom1_idx = bond_lengths_i1[residue_type]  # [B, L, MAX_NUM_BONDS]
    bond_atom1_xyz = atom_wide_data.gather(2, einops.repeat(bond_atom1_idx, "... -> ... 3"))  # [B, L, MAX_NUM_BONDS, 3]
    bond_atom1_mask = atom_wide_mask.gather(2, bond_atom1_idx)  # [B, L, MAX_NUM_BONDS]

    bond_atom2_idx = bond_lengths_i2[residue_type]
    bond_atom2_xyz = atom_wide_data.gather(2, einops.repeat(bond_atom2_idx, "... -> ... 3"))
    bond_atom2_mask = atom_wide_mask.gather(2, bond_atom2_idx)

    bond_lengths_computed = torch.linalg.norm(bond_atom1_xyz - bond_atom2_xyz, dim=-1)  # [B, L, MAX_NUM_BONDS]
    bond_lengths_target = bond_lengths_target[residue_type]  # [B, L, MAX_NUM_BONDS]
    bond_lengths_std = bond_lengths_std[residue_type].clamp(min=1e-3)  # [B, L, MAX_NUM_BONDS]
    bond_lengths_mask = bond_lengths_mask[residue_type] * bond_atom1_mask * bond_atom2_mask  # [B, L, MAX_NUM_BONDS]

    variance = bond_lengths_std.square() + sigma_noise**2
    loss = (bond_lengths_computed - bond_lengths_target).square() / (2 * variance) * bond_lengths_mask

    return loss.sum()


def get_inter_residue_bond_lengths_loss(
    pt, atom_wide_data, atom_wide_mask, sigma_noise=DEFAULT_SIGMA_NOISE, min_std=0.1
):
    """Compute loss for inter-residue bond lengths violation.

    Applied to adjacent residues in the same chain. Naively setting min_std to 0.0 may adversely affect optimization.
    """
    chain_index = pt.topology.chain_index
    residue_index = pt.topology.residue_index
    device = chain_index.device
    dtype = atom_wide_data.dtype

    interres_bond_atom1_idx, interres_bond_atom2_idx, bond_lengths_target, bond_lengths_std = [
        x.to(device) for x in get_between_res_bond_lengths_data()
    ]
    bond_lengths_target, bond_lengths_std = bond_lengths_target.to(dtype), bond_lengths_std.to(dtype)

    B, L = atom_wide_data.size()[:2]
    bond_atom1_xyz = atom_wide_data.gather(2, einops.repeat(interres_bond_atom1_idx, "i -> B L i 3", B=B, L=L))[
        :, :-1
    ]  # [B, L-1, 2, 3]
    bond_atom2_xyz = atom_wide_data.gather(2, einops.repeat(interres_bond_atom2_idx, "i -> B L i 3", B=B, L=L))[
        :, 1:
    ]  # [B, L-1, 2, 3]
    bond_lengths_computed = torch.linalg.norm(bond_atom1_xyz - bond_atom2_xyz, dim=-1)  # [B, L, 2]

    bond_atom1_mask = atom_wide_mask.gather(2, einops.repeat(interres_bond_atom1_idx, "i -> B L i", B=B, L=L))[
        :, :-1
    ]  # [B, L-1, 2]
    bond_atom2_mask = atom_wide_mask.gather(2, einops.repeat(interres_bond_atom2_idx, "i -> B L i", B=B, L=L))[
        :, 1:
    ]  # [B, L-1, 2]
    same_chain_index = chain_index[:, :-1] == chain_index[:, 1:]  # [B, L-1]
    adjacent_residue_index = (residue_index[:, :-1] + 1) == residue_index[:, 1:]  # [B, L-1]
    interres_bond_lengths_mask = (
        bond_atom1_mask * bond_atom2_mask * same_chain_index[..., None] * adjacent_residue_index[..., None]
    )  # [B, L-1, 2]

    variance = (bond_lengths_std.square() + sigma_noise**2).clamp(min=min_std**2)
    loss = (
        (bond_lengths_computed - bond_lengths_target[None, None]).square() / (2 * variance) * interres_bond_lengths_mask
    )

    return loss.sum()


def get_clash_loss_slow(pt, atom_wide_data, atom_wide_mask, std=0.1, sigma_noise=DEFAULT_SIGMA_NOISE):
    """Compute clash loss.

    Naively setting sigma_noise to 0.0 may adversely affect optimization.
    """
    residue_type = pt.residue_type
    chain_index = pt.topology.chain_index
    atom_types_width, atom_types_is_sulfer = [x.to(atom_wide_data.device) for x in get_van_der_waals_data()]
    dtype = atom_wide_data.dtype
    atom_types_width = atom_types_width.to(dtype)

    # compute pairwise distances
    B, L = atom_wide_data.size()[:2]
    natoms = L * n_atom_wide
    atom_wide_data_flatten = atom_wide_data.view(B, natoms, 3)
    pairwise_dist = torch.linalg.norm(
        atom_wide_data_flatten[:, :, None] - atom_wide_data_flatten[:, None], dim=-1
    )  # [B, n_atoms, n_atoms]

    # compute clash loss
    atom_types_width = atom_types_width.view(1, -1).expand(L, -1).reshape(-1)  # [n_atoms]
    pairwise_dist_min_threshold = (
        atom_types_width[None, :, None] + atom_types_width[None, :, None]
    )  # [1, n_atoms, n_atoms]
    variance = std**2 + sigma_noise**2
    clash_loss = torch.relu(pairwise_dist_min_threshold - pairwise_dist).square() / (
        2 * variance
    )  # [B, n_atoms, n_atoms]

    # ---- compute various masks
    # exclude missing atoms
    atom_wide_mask = atom_wide_mask.view(B, natoms)
    pairwise_mask = atom_wide_mask[:, :, None] * atom_wide_mask[:, None, :]  # [B, n_atoms, n_atoms]

    # exclude sulfer-sulfer clashes
    atom_types_is_sulfer = atom_types_is_sulfer.view(1, -1).expand(L, -1).reshape(-1)  # [n_atoms]
    sulfer_pair_mask = (
        1.0 - atom_types_is_sulfer[None, :, None] * atom_types_is_sulfer[None, None, :]
    )  # [1, n_atoms, n_atoms]

    # intermediate mask
    pairwise_mask = pairwise_mask * sulfer_pair_mask

    # TODO: couldn't think of more efficient way to do below
    # -- exclude bonded atom pairs (intra-residues)
    # compute bond indices
    bond_lengths_i1, bond_lengths_i2, _, _, bond_lengths_mask = get_bond_lengths_data()
    bond_atom1_idx = bond_lengths_i1[residue_type]  # [B, L, MAX_NUM_BONDS]
    bond_atom2_idx = bond_lengths_i2[residue_type]  # [B, L, MAX_NUM_BONDS]
    offset_in_length = torch.arange(L, device=bond_atom1_idx.device) * n_atom_wide
    bond_atom1_idx = (bond_atom1_idx + offset_in_length[None, :, None]).reshape(B, -1)  # [B, L * MAX_NUM_BONDS]
    bond_atom2_idx = (bond_atom2_idx + offset_in_length[None, :, None]).reshape(B, -1)  # [B, L * MAX_NUM_BONDS]
    # subset to valid bonds
    bond_lengths_mask = bond_lengths_mask[residue_type].reshape(B, -1)  # [B, L * MAX_NUM_BONDS]
    for b in range(B):
        bond_atom1_idx_ = bond_atom1_idx[b][bond_lengths_mask[b] == 1.0]
        bond_atom2_idx_ = bond_atom2_idx[b][bond_lengths_mask[b] == 1.0]
        pairwise_mask[b, bond_atom1_idx_, bond_atom2_idx_] = 0.0
        pairwise_mask[b, bond_atom2_idx_, bond_atom1_idx_] = 0.0
        pairwise_mask[b].fill_diagonal_(0.0)  # exclude self

    # -- exclude inter-residue bonds
    interres_bond_atom1_idx, interres_bond_atom2_idx, _, _ = get_between_res_bond_lengths_data()
    interres_bond_atom1_idx = (
        einops.repeat(interres_bond_atom1_idx, "i -> B L i", B=B, L=L - 1) + offset_in_length[None, :-1, None]
    )  # [B, L-1, 2]
    interres_bond_atom1_idx = interres_bond_atom1_idx.reshape(B, -1)  # [B, (L-1) * 2]
    interres_bond_atom2_idx = (
        einops.repeat(interres_bond_atom2_idx, "i -> B L i", B=B, L=L - 1) + offset_in_length[None, 1:, None]
    )  # [B, L-1, 2]
    interres_bond_atom2_idx = interres_bond_atom2_idx.reshape(B, -1)  # [B, (L-1) * 2]
    interres_bond_lengths_mask = chain_index[:, :-1] == chain_index[:, 1:]  # [B, L-1]
    interres_bond_lengths_mask = einops.repeat(interres_bond_lengths_mask, "... -> ... 2").reshape(
        B, -1
    )  # [B, (L-1) * 2]
    for b in range(B):
        interres_bond_atom1_idx_ = interres_bond_atom1_idx[b][interres_bond_lengths_mask[b] == 1.0]
        interres_bond_atom2_idx_ = interres_bond_atom2_idx[b][interres_bond_lengths_mask[b] == 1.0]
        pairwise_mask[b, interres_bond_atom1_idx_, interres_bond_atom2_idx_] = 0.0
        pairwise_mask[b, interres_bond_atom2_idx_, interres_bond_atom1_idx_] = 0.0

    loss = clash_loss * pairwise_mask

    return loss.sum()


def get_clash_loss(pt, atom_wide_data, atom_wide_mask, std=0.1, sigma_noise=DEFAULT_SIGMA_NOISE, k=8):
    """Compute clash loss, using k nearest neighbors excluding self.

    Naively setting sigma_noise to 0.0 may adversely affect optimization.
    """
    atom_types_width, atom_types_is_sulfer = [x.to(atom_wide_data.device) for x in get_van_der_waals_data()]
    dtype = atom_wide_data.dtype
    atom_types_width = atom_types_width.to(dtype)
    atom_types_is_sulfer = atom_types_is_sulfer.to(dtype)

    # select type k
    L = atom_wide_data.size(1)
    x = atom_wide_data[:, :, 1]  # ca
    x_i = x.unsqueeze(2)  # [B, L, 1, 3]
    x_j = x.unsqueeze(1)  # [B, 1, L, 3]
    d_ij = torch.linalg.norm(x_i - x_j, dim=-1)  # [B, L, L]
    d_ij = d_ij + torch.eye(L, device=d_ij.device)[None] * 1e6  # exclude self
    k = min(k, L - 1)
    index_knn = torch.topk(d_ij, k=k, dim=2, largest=False, sorted=False).indices  # [B, L, k]

    # compute pairwise distances
    atom_wide_data_i = atom_wide_data.unsqueeze(2)  # [B, L, 1, naw, 3]
    atom_wide_data_j = einops.repeat(atom_wide_data, "b l naw q -> b L l naw q", L=L)  # [B, L, L, naw, 3]
    atom_wide_data_j = atom_wide_data_j.gather(
        2, einops.repeat(index_knn, "... -> ... naw 3", naw=n_atom_wide)
    )  # [B, L, k, naw, 3]
    d_ij = torch.linalg.norm(
        atom_wide_data_i.unsqueeze(-2) - atom_wide_data_j.unsqueeze(-3), dim=-1
    )  # [B, L, k, naw, naw]

    # compute clash loss
    pairwise_dist_min_threshold = atom_types_width[:, None] + atom_types_width[None, :]  # [naw, naw]
    pairwise_dist_min_threshold = pairwise_dist_min_threshold.view(
        1, 1, 1, n_atom_wide, n_atom_wide
    )  # [1, 1, 1, naw, naw]
    variance = std**2 + sigma_noise**2
    clash_loss = torch.relu(pairwise_dist_min_threshold - d_ij).square() / (2 * variance)  # [B, L, k, naw, naw]

    # ---- compute various masks
    # exclude missing atoms
    atom_wide_mask_i = atom_wide_mask.unsqueeze(2)  # [B, L, 1, naw]
    atom_wide_mask_j = einops.repeat(atom_wide_mask, "b l naw -> b L l naw", L=L)  # [B, L, L, naw]
    atom_wide_mask_j = atom_wide_mask_j.gather(
        2, einops.repeat(index_knn, "... -> ... naw", naw=n_atom_wide)
    )  # [B, L, k, naw]
    pairwise_mask = atom_wide_mask_i.unsqueeze(-1) * atom_wide_mask_j.unsqueeze(-2)  # [B, L, k, naw, naw]

    # exclude sulfer-sulfer clashes
    atom_types_is_sulfer = atom_types_is_sulfer[:, None] * atom_types_is_sulfer[None, :]  # [naw, naw]
    sulfer_pair_mask = 1.0 - atom_types_is_sulfer.view(1, 1, 1, n_atom_wide, n_atom_wide)  # [1, 1, 1, naw, naw]

    # exclude inter-residue bonds
    # mask only same-chain and adjacent residue pairs
    chain_index = pt.topology.chain_index  # [B, L]
    chain_index_i = chain_index.unsqueeze(-1)  # [B, L, 1]
    chain_index_j = einops.repeat(chain_index, "b l -> b L l", L=L)  # [B, L, L]
    chain_index_j = chain_index_j.gather(2, index_knn)  # [B, L, k]
    same_chain_index_ij = chain_index_i == chain_index_j  # [B, L, k]

    residue_index = pt.topology.residue_index  # [B, L]
    residue_index_i = residue_index.unsqueeze(-1)  # [B, L, 1]
    residue_index_j = einops.repeat(residue_index, "b l -> b L l", L=L)  # [B, L, L]
    residue_index_j = residue_index_j.gather(2, index_knn)  # [B, L, k]
    adjacent_residue_index_ij = (residue_index_i - residue_index_j).abs() == 1  # [B, L, k]  # adjacent residues

    device = chain_index.device
    idxs1, idxs2 = [x.to(device) for x in get_clash_exclusion_indices()]
    interres_mask = torch.zeros(n_atom_wide, n_atom_wide, dtype=dtype, device=device)  # [naw, naw]
    interres_mask[idxs1, idxs2] = 1.0  # [naw, naw]
    interres_mask[idxs2, idxs1] = 1.0  # [naw, naw]
    interres_mask = (
        interres_mask[None, None, None]
        * same_chain_index_ij[..., None, None]
        * adjacent_residue_index_ij[..., None, None]
    )  # [B, L, k, naw, naw]
    interres_mask = 1.0 - interres_mask

    loss = clash_loss * pairwise_mask * sulfer_pair_mask * interres_mask

    return loss.sum()


def get_bond_angles_loss(pt, atom_wide_data, atom_wide_mask, sigma_noise=DEFAULT_SIGMA_NOISE):
    """Compute loss for bond angles violation.

    Parameters
    ----------
    atom_wide_data : torch.Tensor
        Shape (B, L, naw, 3)
    atom_wide_mask : torch.Tensor
        Shape (B, L, naw)
    residue_type : torch.Tensor

    Returns
    -------
    torch.Tensor
        Loss
    """
    residue_type = pt.residue_type
    bond_angles_i1, bond_angles_i2, bond_angles_i3, bond_angles_target, bond_angles_std, bond_angles_mask = [
        x.to(atom_wide_data.device) for x in get_bond_angles_data()
    ]
    dtype = atom_wide_data.dtype
    bond_angles_target, bond_angles_std, bond_angles_mask = (
        bond_angles_target.to(dtype),
        bond_angles_std.to(dtype),
        bond_angles_mask.to(dtype),
    )

    bond_angle_atom1_idx = bond_angles_i1[residue_type]  # [B, L, MAX_NUM_BOND_ANGLES]
    bond_angle_atom1_xyz = atom_wide_data.gather(
        2, einops.repeat(bond_angle_atom1_idx, "... -> ... 3")
    )  # [B, L, MAX_NUM_BOND_ANGLES, 3]
    bond_angle_atom1_mask = atom_wide_mask.gather(2, bond_angle_atom1_idx)  # [B, L, MAX_NUM_BOND_ANGLES]

    bond_angle_atom2_idx = bond_angles_i2[residue_type]
    bond_angle_atom2_xyz = atom_wide_data.gather(2, einops.repeat(bond_angle_atom2_idx, "... -> ... 3"))
    bond_angle_atom2_mask = atom_wide_mask.gather(2, bond_angle_atom2_idx)

    bond_angle_atom3_idx = bond_angles_i3[residue_type]
    bond_angle_atom3_xyz = atom_wide_data.gather(2, einops.repeat(bond_angle_atom3_idx, "... -> ... 3"))
    bond_angle_atom3_mask = atom_wide_mask.gather(2, bond_angle_atom3_idx)

    bond_angles_computed = get_angle_from_three_points(
        bond_angle_atom1_xyz, bond_angle_atom2_xyz, bond_angle_atom3_xyz
    )  # [B, L, MAX_NUM_BOND_ANGLES]
    bond_angles_target = bond_angles_target[residue_type]  # [B, L, MAX_NUM_BOND_ANGLES]
    # center the angles
    bond_angles_diff = center_angle(bond_angles_computed - bond_angles_target)

    bond_angles_std = bond_angles_std[residue_type].clamp(min=1e-3)  # [B, L, MAX_NUM_BOND_ANGLES]
    bond_angles_mask = (
        bond_angles_mask[residue_type] * bond_angle_atom1_mask * bond_angle_atom2_mask * bond_angle_atom3_mask
    )  # [B, L, MAX_NUM_BOND_ANGLES]

    # subset to valid bond angles
    bond_angles_mask = bond_angles_mask.reshape(-1)
    ivalid_bond_angles = bond_angles_mask == 1.0
    bond_angles_diff = bond_angles_diff.reshape(-1)[ivalid_bond_angles]
    bond_angles_std = bond_angles_std.reshape(-1)[ivalid_bond_angles]

    std = (bond_angles_std**2 + sigma_noise**2).sqrt()

    loss = -wrapped_normal_unnormalized_log_density(bond_angles_diff, std, N=10, prefactor=2.0)

    return loss.sum()


def get_between_residue_bond_angles_loss(pt, atom_wide_data, atom_wide_mask, sigma_noise=DEFAULT_SIGMA_NOISE):
    """Compute loss for bond angles violation between residues."""
    chain_index = pt.topology.chain_index
    residue_index = pt.topology.residue_index
    (
        interres_bond_angles_atom1_idx,
        interres_bond_angles_atom2_idx,
        interres_bond_angles_atom3_idx,
        interres_bond_angles_target,
        interres_bond_angles_std,
    ) = [x.to(atom_wide_data.device) if isinstance(x, torch.Tensor) else x for x in get_between_res_bond_angles_data()]
    dtype = atom_wide_data.dtype
    interres_bond_angles_target, interres_bond_angles_std = (
        interres_bond_angles_target.to(dtype),
        interres_bond_angles_std.to(dtype),
    )

    B, L = atom_wide_data.size()[:2]
    interres_bond_angle_atom1_xyz = atom_wide_data.gather(
        2, einops.repeat(interres_bond_angles_atom1_idx, "i -> B L i 3", B=B, L=L)
    )[:, :-1]  # [B, L-1, 2, 3]
    interres_bond_angle_atom1_mask = atom_wide_mask.gather(
        2, einops.repeat(interres_bond_angles_atom1_idx, "i -> B L i", B=B, L=L)
    )[:, :-1]  # [B, L-1, 2]

    n_iplus1, c_i = interres_bond_angles_atom2_idx
    interres_bond_angle_atom2_xyz_part1 = atom_wide_data[:, 1:, n_iplus1].unsqueeze(-2)  # [B, L-1, 1, 3]
    interres_bond_angle_atom2_xyz_part2 = atom_wide_data[:, :-1, c_i].unsqueeze(-2)  # [B, L-1, 1, 3]
    interres_bond_angle_atom2_xyz = torch.cat(
        [interres_bond_angle_atom2_xyz_part1, interres_bond_angle_atom2_xyz_part2], dim=-2
    )  # [B, L-1, 2, 3]
    interres_bond_angle_atom2_mask_part1 = atom_wide_mask[:, 1:, n_iplus1].unsqueeze(-1)  # [B, L-1, 1]
    interres_bond_angle_atom2_mask_part2 = atom_wide_mask[:, :-1, c_i].unsqueeze(-1)  # [B, L-1, 1]
    interres_bond_angle_atom2_mask = torch.cat(
        [interres_bond_angle_atom2_mask_part1, interres_bond_angle_atom2_mask_part2], dim=-1
    )  # [B, L-1, 2]

    interres_bond_angle_atom3_xyz = atom_wide_data.gather(
        2, einops.repeat(interres_bond_angles_atom3_idx, "i -> B L i 3", B=B, L=L)
    )[:, 1:]  # [B, L-1, 2, 3]
    interres_bond_angle_atom3_mask = atom_wide_mask.gather(
        2, einops.repeat(interres_bond_angles_atom3_idx, "i -> B L i", B=B, L=L)
    )[:, 1:]  # [B, L-1, 2]

    interres_bond_angles_computed = get_angle_from_three_points(
        interres_bond_angle_atom1_xyz, interres_bond_angle_atom2_xyz, interres_bond_angle_atom3_xyz
    )  # [B, L-1, 2]
    interres_bond_angles_target = interres_bond_angles_target[None, None, :]  # [1, 1, 2]
    interres_bond_angles_diff = center_angle(interres_bond_angles_computed - interres_bond_angles_target)

    same_chain_index = chain_index[:, :-1] == chain_index[:, 1:]  # [B, L-1]
    adjacent_residue_index = (residue_index[:, :-1] + 1) == residue_index[:, 1:]  # [B, L-1]
    interres_bond_angles_mask = (
        interres_bond_angle_atom1_mask
        * interres_bond_angle_atom2_mask
        * interres_bond_angle_atom3_mask
        * same_chain_index[..., None]
        * adjacent_residue_index[..., None]
    )  # [B, L-1, 2]

    # subset to valid bond angles
    interres_bond_angles_mask = interres_bond_angles_mask.reshape(-1)
    ivalid_interres_bond_angles = interres_bond_angles_mask == 1.0
    interres_bond_angles_diff = interres_bond_angles_diff.reshape(-1)[ivalid_interres_bond_angles]
    interres_bond_angles_std = (
        interres_bond_angles_std[None, None, :].expand(B, L - 1, -1).reshape(-1)[ivalid_interres_bond_angles]
    )

    # loss
    std = (interres_bond_angles_std**2 + sigma_noise**2).sqrt()
    loss = -wrapped_normal_unnormalized_log_density(interres_bond_angles_diff, std, N=10, prefactor=2.0)

    return loss.sum()


def get_angle_from_three_points(a, b, c):
    """Compute angle between three points a, b, c.

    Parameters
    ----------
    a : torch.Tensor
        Shape (..., 3)
    b : torch.Tensor
        Shape (..., 3)
    c : torch.Tensor
        Shape (..., 3)

    Returns
    -------
    torch.Tensor
        Shape (...)
    """
    v1 = a - b
    v2 = c - b
    v1 = F.normalize(v1, dim=-1, eps=1e-6)
    v2 = F.normalize(v2, dim=-1, eps=1e-6)
    cos_angles = (v1 * v2).sum(dim=-1)
    angles = cos_angles.acos()

    return angles


class GeometricLossGuidance(GuidanceModule):
    """Guidance module based on geometric loss functions."""

    def __init__(
        self, strength: float = 1.0, scale_sigma: float = 1.0, k_clash=64
    ):
        """Initialize guidance module.

        Parameters
        ----------
        k_clash
            Number of nearest neighbors to consider for clash loss, by default 64
        """
        super().__init__(strength=strength, scale_sigma=scale_sigma)
        self.k_clash = k_clash

    def forward(
        self, pt: ProteinBBT, dynamics: ProteinBBTDynamics, t: torch.Tensor
    ) -> ProteinBBTTangent:
        sigma_noise = self._compute_sigma_noise(dynamics, t)

        funcs = [
            partial(get_intra_residue_bond_lengths_loss, sigma_noise=sigma_noise),
            partial(get_inter_residue_bond_lengths_loss, sigma_noise=sigma_noise),
            # FIXME: bond angles loss is not working well
            # partial(get_bond_angles_loss, sigma_noise=sigma_noise / self._radius_gyration),
            # partial(get_between_residue_bond_angles_loss, sigma_noise=sigma_noise / self._radius_gyration),
            partial(get_clash_loss, sigma_noise=sigma_noise, k=self.k_clash),
        ]

        # NOTE: sign convention
        return -self.strength * get_protein_bbt_grad(pt, *funcs)
