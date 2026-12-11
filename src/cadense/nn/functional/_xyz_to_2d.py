import einops
import torch
import torch.nn.functional as F

from cadense.extern.openfold.np.residue_constants import n_atom_wide
from cadense.geometry import matrix_to_quaternion
from cadense.nn.functional import coordinates_to_dihedral, rbf_multitrack

# ideal N, CA, C initial coordinates
# JHL: these generally match values in extern.openfold.np.residue_constants
init_N = torch.tensor([-0.5272, 1.3593, 0.000]).float()
init_CA = torch.zeros_like(init_N)
init_C = torch.tensor([1.5233, 0.000, 0.000]).float()
INIT_CRDS = torch.full((27, 3), torch.nan)
N_CA_C = torch.stack((init_N, init_CA, init_C), dim=0)
INIT_CRDS[:3] = N_CA_C  # (3,3)
N_BASIS_RBF = 32


def get_backbone_coords(rotations: torch.Tensor, translations: torch.Tensor) -> torch.Tensor:
    """Get backbone coordinates from rotations and translations.

    Parameters
    ----------
    rotations : torch.Tensor  [B, L, 3, 3]
        Rotations to apply to the backbone.
    translations : torch.Tensor  [B, L, 3]

    Returns
    -------
    coords : torch.Tensor  [B, L, 3, 3]
        3D coordinates of the backbone atoms (N, Ca, C) of the residues.
    """
    B, L = rotations.shape[:2]
    coords = torch.einsum("blij,nj->blni", rotations, INIT_CRDS.to(rotations.device))
    coords += translations[..., None, :]

    return coords


def get_planar_angles(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Calculate planar angles.

    For all consecutive triples (a[i],b[i],c[i]), calculate the planar angle
    from Cartesian coordinates of three sets of atoms a, b, c

    Parameters
    ----------
    a, b, c : torch.Tensor [B, L, 3]
        3D coordinates of the atoms

    Returns
    -------
    planar_angles : torch.Tensor [B, L]
        Planar angles in radians
    """
    v = a - b
    w = c - b
    v /= torch.norm(v, dim=-1, keepdim=True)
    w /= torch.norm(w, dim=-1, keepdim=True)
    vw = torch.sum(v * w, dim=-1)

    planar_angles = torch.acos(vw)

    return planar_angles


def dist_to_onehot(dist: torch.Tensor, d_min: float = 2.0, d_max: float = 20.0, d_bins: int = 36) -> torch.Tensor:
    """Embed distances into one-hot vectors.

    Parameters
    ----------
    dist : torch.Tensor  [B, L, L]
        Pairwise distances between atoms.
    d_min : float
        Minimum distance between two residues.
    d_max : float
        Maximum distance between two residues.
    d_bins : int
        Number of bins to discretize the distances.
    """
    dist[torch.isnan(dist)] = 999.9
    dstep = (d_max - d_min) / d_bins
    dbins = torch.linspace(d_min + dstep, d_max, d_bins, dtype=dist.dtype, device=dist.device)
    db = torch.bucketize(dist.contiguous(), dbins).long()
    dist = F.one_hot(db, num_classes=n_atom_wide).float()

    return dist


def xyz_to_c6d(
    xyz: torch.Tensor,
    d_max: float = 20.0,
) -> torch.masked.MaskedTensor:
    """
    Convert 3D coordinates to 4D coordinates (distances, dihedrals, angles).

    6 refers to distance, dihedrals (w, theta [1,2], theta [2,1]), and
    angles (psi [1,2], psi [2,1]) which fully define the relative position of two residues
    w.r.t their backbones.

    Parameters
    ----------
    xyz : torch.Tensor  [B, L, 3, 3]
        3D coordinates of the backbone atoms (N, Ca, C) of the residues.
    d_max : float
        Maximum distance between two residues.

    Returns
    -------
    c6d : torch.Tensor  [B, L, L, 4]
        4D coordinates. Stacked dist, omega, theta, phi 2D maps.
    """
    B, L = xyz.shape[:2]

    # three anchor atoms
    N = xyz[:, :, 0]
    Ca = xyz[:, :, 1]
    C = xyz[:, :, 2]

    # recreate Cb given N, Ca, C
    b = Ca - N
    c = C - Ca
    a = torch.cross(b, c, dim=-1)
    Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca

    c6d = torch.zeros([B, L, L, 4], dtype=xyz.dtype, device=xyz.device)
    pair_dists = torch.cdist(Cb, Cb, p=2)  # [B, L, L]
    pair_dists[torch.isnan(pair_dists)] = 999.9
    c6d[..., 0] = pair_dists + 999.9 * torch.eye(L, device=xyz.device)[None, ...]
    b, i, j = torch.where(c6d[..., 0] < d_max)

    coords = torch.stack((Ca[b, i], Cb[b, i], Cb[b, j], Ca[b, j]), dim=-2)
    c6d[b, i, j, torch.full_like(b, 1)] = coordinates_to_dihedral(coords)
    coords = torch.stack([N[b, i], Ca[b, i], Cb[b, i], Cb[b, j]], dim=-2)
    c6d[b, i, j, torch.full_like(b, 2)] = coordinates_to_dihedral(coords)
    c6d[b, i, j, torch.full_like(b, 3)] = get_planar_angles(Ca[b, i], Cb[b, i], Cb[b, j])

    # clamp long-range distances
    c6d[..., 0][c6d[..., 0] >= d_max] = 999.9

    mask = torch.zeros((B, L, L, 4), dtype=torch.bool, device=xyz.device)
    mask[b, i, j] = True  # TODO: is this indexing correct?

    return torch.masked.masked_tensor(c6d, mask)


def xyz_to_t2d(xyz_t: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
    """
    Convert template 3D coordinates into 2D distance and dihedral maps.

    T = template (ideal) 3D coordinates of the backbone atoms
        (N, Ca, C) of the residues.

    Parameters
    ----------
    xyz_t : torch.Tensor  [B, T, L, 3, 3]
        3D coordinates of the backbone atoms (N, Ca, C) of the residues.
    confidence : torch.Tensor  [B, T, L, L, 1]
        Confidence in the ground-truth data for each residue in the system.

    Returns
    -------
    t2d : torch.Tensor  [B, T, L, L, 32 + 6 + 1]
        2D coordinates. Stacked dist, omega 2D maps.
        For 32 rbf bases over , 6 angles, 1 confidence
    """
    B, T, L = xyz_t.shape[:3]
    c6d = xyz_to_c6d(xyz_t[:, :, :, :3].view(B * T, L, 3, 3))
    c6d, mask = c6d.get_data(), c6d.get_mask()
    c6d = c6d.view(B, T, L, L, 4)
    mask = mask.view(B, T, L, L, 4)
    dist = rbf_multitrack(c6d[..., 0], D_count=N_BASIS_RBF)  # [B, T, L, L, 32]

    orien = torch.cat((torch.sin(c6d[..., 1:]), torch.cos(c6d[..., 1:])), dim=-1)  # [B, T, L, L, 6]
    t2d = torch.cat((dist, orien, confidence), dim=-1)
    t2d[torch.isnan(t2d)] = 0.0

    return t2d


def bb_xyz_to_t2d(xyz_bb: torch.Tensor, res_confidence: torch.Tensor) -> torch.Tensor:
    """
    Convert backbone 3D coordinates into 2D distance and dihedral maps.

    Parameters
    ----------
    xyz_bb : torch.Tensor  [B, L, 3, 3]
        3D coordinates of the backbone atoms (N, Ca, C) of the residues.
    res_confidence : torch.Tensor  [B, L]
        Confidence in the ground-truth data for each residue in the system.

    Returns
    -------
    t2d : torch.Tensor  [B, L, L, 42 + 6 + 1]
        2D coordinates. Stacked dist, omega 2D maps.
        For 42 atom type distances, 6 angles, 1 confidence
    """
    B, L = xyz_bb.shape[:2]
    res_confidence = res_confidence[..., None] * res_confidence[..., None, :]  # [B, L, L]
    res_confidence = res_confidence.view(B, 1, L, L, 1)
    t2d = xyz_to_t2d(xyz_bb.unsqueeze(1), res_confidence)  # [B, 1, L, L, 42 + 6 + 1]
    t2d = t2d.squeeze(1)

    return t2d


def geometric_features_6x6(r: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute geometric features based on ProteinBBT global frames rotations and translations.

    Parameters
    ----------
    r : torch.Tensor [B, L, 6, 3, 3]
        Global frames rotations.
    t : torch.Tensor [B, L, 6, 3]
        Global frames translations.
    mask : torch.Tensor [B, L, 6]
        Global frames mask.

    Returns
    -------
    t2d : torch.Tensor [B, L, L, 36 * (1 + 3 + 4) + N_BASIS_RBF]
        N_BASIS_RBF is the number of radial basis functions used for distance embedding.
        36 is 6 * 6, the number of pairwise combinations of global frames for a pair of residues.
        The 1 + 3 + 4 are the log distance, translation, and quaternion.
    """
    B, L = mask.shape[:2]

    r_i = r[:, :, None, :, None]  # [B, L, 1, 6, 1, 3, 3]
    r_j = r[:, None, :, None, :]  # [B, 1, L, 1, 6, 3, 3]
    t_i = t[:, :, None, :, None]  # [B, L, 1, 6, 1, 3]
    t_j = t[:, None, :, None, :]  # [B, 1, L, 1, 6, 3]
    mask_i = mask[:, :, None, :, None]  # [B, L, 1, 6, 1]
    mask_j = mask[:, None, :, None, :]  # [B, 1, L, 1, 6]

    # compute inverse transform T_i^-1 * T_j; T \in SE(3)
    r_ij = torch.einsum("...ji, ...jk -> ...ik", r_i, r_j)  # [B, L, L, 6, 6, 3, 3]
    t_ij = torch.einsum("...ji, ...j -> ...i", r_i, t_j - t_i)  # [B, L, L, 6, 6, 3]

    # compute features
    t_ij_norm = torch.norm(t_ij, dim=-1, keepdim=True).clamp(min=1e-3)  # [B, L, L, 6, 6, 1]
    log_t_ij_norm = torch.log(t_ij_norm)  # [B, L, L, 6, 6, 1]
    t_ij = t_ij / t_ij_norm  # [B, L, L, 6, 6, 3]
    q_ij = matrix_to_quaternion(r_ij)  # [B, L, L, 6, 6, 4]
    # zero out masked values
    mask_ij = (mask_i * mask_j).unsqueeze(-1)  # [B, L, L, 6, 6, 1]

    # concatenate features
    t2d = torch.cat([log_t_ij_norm, t_ij, q_ij], dim=-1)  # [B, L, L, 6, 6, (1 + 3 + 4)]

    # fill masked values with -10
    mask_index = einops.repeat(mask_ij == 0.0, "... 1 -> ... d", d=t2d.shape[-1])  # assume mask is float
    t2d.masked_fill_(mask_index, -10)

    # flatten features
    t2d = t2d.view(B, L, L, -1)  # [B, L, L, 36 * (1 + 3 + 4)]

    # add rbf for bb distances
    dist_bb = t_ij_norm[:, :, :, 0, 0, 0]  # [B, L, L]
    rbf_bb = rbf_multitrack(dist_bb, D_min=0.0, D_count=N_BASIS_RBF, D_sigma=1.0)  # [B, L, L, N_BASIS_RBF]
    rbf_bb = rbf_bb * mask_ij[:, :, :, 0, 0]  # [B, L, L, N_BASIS_RBF]

    # concatenate rbf
    t2d = torch.cat([t2d, rbf_bb], dim=-1)  # [B, L, L, 36 * (1 + 3 + 4) + N_BASIS_RBF]

    return t2d
