import math
from math import pi
from typing import List, Tuple

import torch
from torch import Tensor
from torch.masked import MaskedTensor

PI_div_2 = pi / 2.0


def log_linspace(low, high, n_steps: int, dtype=torch.float32) -> torch.Tensor:
    grid = torch.linspace(0, 1, n_steps, dtype=dtype)
    return low ** (1 - grid) * high**grid


def tensorfy_float(val, size, device, dtype=torch.float32):
    return torch.full(size, val, device=device, dtype=dtype)


def eye_like(tensor: torch.Tensor) -> torch.Tensor:
    """Create a batch of 3x3 identity matrices like `tensor`.

    Makes https://github.com/pytorch/pytorch/issues/9244 come true.
    """
    return torch.eye(3, device=tensor.device, dtype=tensor.dtype).repeat(*tensor.size()[:-2], 1, 1)


def matrix_pow(matrix: torch.Tensor, p: float) -> torch.Tensor:
    """Power of a matrix using Eigen Decomposition.

    Args:
        matrix: matrix
        p: power
    Returns:
        Power of a matrix

    source: https://discuss.pytorch.org/t/pytorch-square-root-of-a-positive-semi-definite-matrix/100138/5
    """
    vals, vecs = torch.linalg.eig(matrix)
    vals = torch.view_as_real(vals)[:, 0]
    vecs = torch.view_as_real(vecs)[:, :, 0]
    vals_pow = vals.pow(p)
    matrix_pow = torch.matmul(vecs, torch.matmul(torch.diag(vals_pow), torch.inverse(vecs)))
    return matrix_pow


def covar_mat_for_one_intra_residue(n, rho):
    # rho: off-diag covariance matrix element
    cov = torch.ones((n, n)) * rho + torch.eye(n) * (1 - rho)
    R = matrix_pow(cov, 0.5)
    R_inv = torch.linalg.inv(R)

    return R, R_inv


def covar_mat_for_all_intra_residues(resnum, rho, method="sparse", covar_mats=None):
    numres_total = resnum.max().item() + 1
    num_nodes = len(resnum)

    if method == "sparse":
        if covar_mats is None:
            covar_mats = {
                n: [x.to_sparse().to(resnum.device) for x in covar_mat_for_one_intra_residue(n, rho)]
                for n in range(1, 5, 1)
            }
        else:
            # move to right device
            covar_mats = {n: [x.to(resnum.device).clone() for x in xs] for n, xs in covar_mats.items()}
        # sparse
        inds = []
        vs = []
        vs_inv = []
        for resn in range(numres_total):
            idxs = torch.where(resnum == resn)[0]
            n = len(idxs)
            rs, r_invs = covar_mats[n]
            vs.append(rs.values())
            vs_inv.append(r_invs.values())

            # shared inds
            inds_ = rs.indices()  # [2, n x n]
            inds.append(idxs[inds_])

        inds = torch.cat(inds, dim=1)
        vs = torch.cat(vs)
        vs_inv = torch.cat(vs_inv)
        R_sparse = torch.sparse_coo_tensor(inds, vs, (num_nodes, num_nodes)).coalesce()
        R_inv_sparse = torch.sparse_coo_tensor(inds, vs_inv, (num_nodes, num_nodes)).coalesce()
        # torch.allclose(R_sparse.to_dense(), R)
        return R_sparse, R_inv_sparse
    elif method == "dense":
        covar_mats = {n: covar_mat_for_one_intra_residue(n, rho) for n in range(1, 5, 1)}

        # determine how to scatter
        isort = torch.argsort(resnum)
        iscatter = torch.argsort(isort)

        # determine # nodes for each residue
        ncg_counts = torch.bincount(resnum)

        # dense via block diag
        R = torch.block_diag(*(covar_mats[n.item()][0] for n in ncg_counts))
        R = R[:, iscatter][iscatter, :]

        # direct sparse tensor creation
        return R
    else:
        raise ValueError


def sample_bernoulli(n, p, device):
    return torch.bernoulli(torch.full((n,), p, device=device))


def ShiftedSoftPlus(x):
    return torch.nn.functional.softplus(x) - math.log(2.0)


# https://github.com/mir-group/nequip/blob/main/nequip/nn/cutoffs.py
def _poly_cutoff(x: torch.Tensor, factor: float, p: float = 6.0) -> torch.Tensor:
    x = x * factor

    out = 1.0
    out = out - (((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(x, p))
    out = out + (p * (p + 2.0) * torch.pow(x, p + 1.0))
    out = out - ((p * (p + 1.0) / 2) * torch.pow(x, p + 2.0))

    return out * (x < 1.0)


class PolynomialCutoff(torch.nn.Module):
    _factor: float
    p: float

    def __init__(self, r_max: float, p: float = 6):
        """Polynomial cutoff, as proposed in DimeNet.

        ref: https://arxiv.org/abs/2003.03123

        Parameters
        ----------
        r_max : float
            Cutoff radius
        p : int
            Power used in envelope function
        """
        super().__init__()
        assert p >= 2.0
        self.p = float(p)
        self._factor = 1.0 / float(r_max)

    def forward(self, x):
        """Evaluate cutoff function.

        x: torch.Tensor, input distance
        """
        return _poly_cutoff(x, self._factor, p=self.p)


def compose_rotations(R1, R2):
    return torch.einsum("...ij,...jk->...ik", R1, R2)


def similarity_transform(R, R_update):
    return torch.einsum("rij,rjk,rlk->ril", R_update, R, R_update)


def get_euclidean(pos):
    """af2 alg 21."""
    # pos [N, 3, 3]
    T = pos[:, 1]
    # ---- previously these were switched 0 <-> 2
    v1 = pos[:, 2] - T
    v2 = pos[:, 0] - T
    R = get_rot_6D(v1, v2)

    return T, R


def get_rot_6D(v1, v2, eps=1e-8):
    norm1 = torch.linalg.norm(v1, dim=1, keepdim=True)
    e1 = v1 / norm1
    u2 = v2 - torch.sum(v2 * e1, dim=1, keepdim=True) * e1
    norm_u = torch.linalg.norm(u2, dim=1, keepdim=True)
    e2 = u2 / norm_u
    e3 = torch.cross(e1, e2)  # for original CG scheme
    # e3 = torch.cross(e2, e1) # changed for bbt rep; could introduce sneaky error
    R = torch.stack([e1, e2, e3], dim=2)

    return R


def angle_to_rotation_x(angle, dim=2):
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    dr_torsions = rotation_x(cos_angle, sin_angle, dim=dim)

    return dr_torsions


def rotation_x_to_angle(rotation_x):
    a, b = rotation_x.size()[-2:]  # assume last two dims are the rotations
    assert a == 3 and b == 3
    # get angle with proper support [-pi, pi]
    cos_angle = rotation_x[..., 1, 1].clamp(min=-1.0, max=1.0)  # the clamping seems important while there is some error
    sin_angle = rotation_x[..., 2, 1]
    angle = torch.acos(cos_angle)
    angle[sin_angle < 0] = -angle[sin_angle < 0]  # [-pi, pi]

    return angle


def rotation_x(cos_angle, sin_angle, dim=1):
    ones = torch.ones_like(cos_angle)
    zeros = torch.zeros_like(cos_angle)
    R = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=dim),
            torch.stack([zeros, cos_angle, -sin_angle], dim=dim),
            torch.stack([zeros, sin_angle, cos_angle], dim=dim),
        ],
        dim=dim,
    )
    return R


def get_random_rotation_x(size, dtype, device, eps=1e-8):
    """Size is an integer tuple."""
    s1 = torch.randn(size, dtype=dtype, device=device)
    s2 = torch.randn(size, dtype=dtype, device=device)
    # to avoid mishap if both s1/s2 are really small? this doesn't seem necessary though
    s1 = torch.where(s1 >= 0, s1 + eps, s1 - eps)
    angle_vec_norm = (s1**2 + s2**2).sqrt()
    cos, sin = s1 / angle_vec_norm, s2 / angle_vec_norm
    dr_torsions = rotation_x(cos, sin, dim=len(size))

    return dr_torsions


def get_knn_within_r(x, k, r):
    """Get knn graph within r.

    useful for limiting num of connections
    x [N, 3]
    k: max edges
    r: radius
    """
    # knn_graph doesn't work for k >=100
    # src, dst = knn_graph(x, k, batch=None, loop=False, flow='source_to_target')
    # iselect = (x[src] - x[dst]).square().sum(dim=1) < r**2

    x_src = x[:, None]
    x_dst = x[None, :]
    dist = (x_dst - x_src).square().sum(dim=-1)

    k = min(k + 1, len(x))
    _, indices = torch.topk(dist, k, dim=1, largest=False, sorted=False)
    src = indices[:, 1:].flatten()  # to remove self-loop
    dst = torch.arange(len(x), device=src.device).repeat_interleave(k - 1)
    iselect = dist[dst, src] < r**2
    src, dst = src[iselect], dst[iselect]

    return torch.stack([src, dst], dim=0)


def get_random_graph(r, k, rc):
    """Get random graph.

    useful for limiting num of connections
    r [N, N]
    k: inverse cubic samples
    rc: radius cutoff; should be bigger than the furthest
    """
    # inverse cubic -- gumbel top k trick
    N = len(r)
    k = min(k, N - 1)
    u = torch.rand(N, device=r.device)
    lnr = r.log()
    exp_c = -3 * lnr
    exp_c = exp_c - exp_c.min(dim=1).values
    z = exp_c.log() - (-u.log()).log()
    src = torch.topk(z, k + 1, dim=1, largest=True, sorted=False).indices[:, 1:].flatten()  # exclude self
    dst = torch.arange(N, device=src.device).repeat_interleave(k)
    iselect = r[dst, src] < rc
    src, dst = src[iselect], dst[iselect]

    return src, dst


def R_from_quaternion_u(u):
    norm = (1 + u.square().sum(dim=1)).sqrt()
    b, c, d = u.T / norm
    a = 1 / norm

    a2 = a.square()
    b2 = b.square()
    c2 = c.square()
    d2 = d.square()
    bc2 = 2 * b * c
    ad2 = 2 * a * d
    bd2 = 2 * b * d
    ac2 = 2 * a * c
    cd2 = 2 * c * d
    ab2 = 2 * a * b
    # R = [[a**2 + b**2 - c**2 - d**2, 2*b*c - 2*a*d, 2*b*d + 2*a*c],
    #      [2*b*c + 2*a*d, a**2 - b**2 + c**2 - d**2, 2*c*d - 2*a*b],
    #      [2*b*d - 2*a*c, 2*c*d + 2*a*b, a**2 - b**2 - c**2 + d**2]]
    m12 = bc2 - ad2
    m32 = cd2 + ab2
    m22 = a2 - b2 + c2 - d2
    m21 = bc2 + ad2
    m23 = cd2 - ab2
    R = torch.stack(
        [
            torch.stack([a2 + b2 - c2 - d2, m12, bd2 + ac2], dim=1),
            torch.stack([m21, m22, m23], dim=1),
            torch.stack([bd2 - ac2, m32, a2 - b2 - c2 + d2], dim=1),
        ],
        dim=1,
    )

    # # there could be numerical instability at identity?
    # q = torch.cat([a.unsqueeze(1), b.unsqueeze(1), c.unsqueeze(1), d.unsqueeze(1)], dim=1)
    # R = o3.quaternion_to_matrix(q)
    # assert torch.allclose(R1, R, atol=1e-4)

    # # compute euler angles as needed to construct D-matrices
    # # no grads on euler angles
    # # alpha, beta, gamma = None, None, None
    # with torch.no_grad():
    #     # YZY convention used in e3nn
    #     alpha = torch.arctan2(m12, m32)
    #     # todo: likely there is a better solution!
    #     beta = torch.arctan2(torch.clamp((1 - m22.square()), min=1e-12).sqrt(), m22)
    #     gamma = torch.arctan2(m21, -m23)

    return R  # , alpha, beta, gamma


# def compute_rmsd(x1, x2, niter=4, retain_frac=0.95, mask=None):
#    """
#    x1, x2 [N, 3]; torch.Tensors
#
#    returns transformation that bring x1 to x2
#
#    mask applies symmetrically to both
#    """
#    if retain_frac >= 1.0:
#        niter = 1
#        retain_frac = 1.0
#
#    x1_, x2_ = x1.clone(), x2.clone()
#    if mask is None:
#        mask = torch.ones(len(x1_), device=x1_.device)
#    mask_ = mask.clone()
#
#    for i in range(niter):
#        T, R = get_euclidean_kabsch(x2_.reshape(1, -1, 3), x1_.reshape(1, -1, 3), mask_.reshape(1, -1))
#        if i < niter - 1:
#            x1_shifted = torch.einsum("ij,rj->ri", R.squeeze(0), x1_) + T
#            d2 = (x2_ - x1_shifted).square().sum(-1)
#            d2_max = torch.quantile(d2, retain_frac)
#            isubset = (d2 < d2_max) & (mask_ == 1.0)
#            x1_, x2_, mask_ = x1_[isubset], x2_[isubset], mask_[isubset]
#
#    # use the last to transform x1
#    x1_shifted = torch.einsum("ij,rj->ri", R.squeeze(0), x1) + T
#    d2 = (x2 - x1_shifted).square().sum(-1)
#    d2_max = torch.quantile(d2, retain_frac)
#    isubset = (d2 < d2_max) & (mask == 1.0)
#    rmsd = ((x2[isubset] - x1_shifted[isubset]).square().sum() / isubset.sum()).sqrt()
#
#    return x1_shifted, R.squeeze(0), T.squeeze(0), rmsd


def get_chain_boundaries(chain_index: MaskedTensor) -> List[Tuple[list]]:
    """Get the boundaries of chains from a chain index tensor, that only looks at chain_index.get_data().

    Note that this function is not aware of the mask locations and will return the chain boundaries as if the mask was not present.
    If the protein sequence is padded, the chain boundaries will be incorrect.
    It is assumed that chain_index is for a single protein, so B=1.

    Parameters
    ----------
    chain_index
        A `[1, L]` or `[L]`-shaped tensor of chain indices.

    Returns
    -------
    A `num_chains` length list of chain boundaries with the form `[(start1,end1), (start2,end2), ...]`.
    """
    # chain_index must be a 1D tensor or a 2D tensor with batch size 1
    assert chain_index.dim() == 1 or (chain_index.dim() == 2 and chain_index.size(0) == 1)

    dt = chain_index.get_data().squeeze()  # remove singelton batch dimension if it exists

    unique, inverse = torch.unique(dt, sorted=True, return_inverse=True)
    perm = torch.arange(inverse.size(0))
    ends = inverse.new_empty(unique.size(0)).scatter_(0, inverse, perm) + 1  # end index exclusive
    inverse, perm = inverse.flip(0), perm.flip(0)
    starts = inverse.new_empty(unique.size(0)).scatter_(0, inverse, perm)  # start index inclusive
    chain_boundaries = list(zip(starts.tolist(), ends.tolist()))
    return chain_boundaries


def get_chain_boundaries_linear_sweep(chain_index: MaskedTensor) -> List[Tuple[list]]:
    """Get the boundaries of chains from a chain index tensor, that only looks at chain_index.get_data().

    This function is not aware of the mask locations and will return the chain boundaries as if the mask was not present.

    Parameters
    ----------
    chain_index : MaskedTensor
        A `[1, L]` or `[L]`-shaped tensor of chain indices.

    Returns
    -------
    List[Tuple[list]]
        A `num_chains` length list of chain boundaries with the form `[(start1,end1), (start2,end2), ...]`.
    """
    assert chain_index.dim() == 1 or (chain_index.dim() == 2 and chain_index.size(0) == 1)

    dt = chain_index.get_data().squeeze()  # remove singelton batch dimension if it exists

    starts = []
    ends = []
    prev = -1
    for i, v in enumerate(dt):
        if prev == -1:
            starts.append(i)
        if prev != -1 and prev != v:
            starts.append(i)
            ends.append(i)
        if i == dt.size(0) - 1:
            ends.append(i + 1)
        prev = v

    chain_boundaries = list(zip(starts, ends))
    return chain_boundaries


def get_masked_chain_boundaries(chain_index: Tensor, mask: Tensor, ignore_mask: bool = False) -> List[Tuple[list]]:
    """Get the boundaries of chains from a chain index tensor, that is aware of the mask locations.

    Note that this function can handle batch dimension B>=1. Since this method is aware of mask locations,
    it will return the correct chain boundaries even if the protein sequence is padded.

    Parameters
    ----------
    chain_index
        A `[B, L]`-shaped tensor of chain indices.

    Returns
    -------
    A `B` length list of chain boundaries with the form `[[(start1,end1), (start2,end2), ...], [(start1,end1), (start2,end2), ...], ...]`.
    """
    dt = torch.empty_like(chain_index)
    msk = torch.empty_like(mask)
    dt.copy_(chain_index)
    msk.copy_(mask)
    if not ignore_mask:
        dt[~msk] = -1
    chain_boundaries = []
    for b in range(dt.shape[0]):
        starts = []
        ends = []
        prev = -1
        for i, v in enumerate(dt[b]):
            if prev == -1 and v != -1:
                starts.append(i)
            if prev != -1 and v != -1 and prev != v:
                starts.append(i)
                ends.append(i)
            if prev != -1 and v == -1:
                ends.append(i)
            elif prev != -1 and i == dt.shape[1] - 1:
                ends.append(i + 1)
            prev = v

        chain_boundaries.append(list(zip(starts, ends)))
    return chain_boundaries
