import einops
import torch

from cadense import (
    ProteinBBT,
    ProteinBBTTangent,
    Rigid,
    RigidTangent,
)
from cadense.geometry import axis_angle_to_matrix
from cadense.utils import (
    masked_scatter_mean,
    scatter,
    subtract_masked_scatter_mean,
)

def _evolve_to_enable_grad(p: ProteinBBT):
    """Return a new ProteinBBT with enabled grads on intrinsic dofs.

    Need to return extra variables to compute energy "manually" and retrieve grads.

    Parameters
    ----------
    p : ProteinBBT
        ProteinBBT instance

    Returns
    -------
    ProteinBBT,
        ProteinBBT instance with grad enabled, global_frames, global_frames_mask, bb_angle_axis_update, group_angle_axis_update
    """
    bb_angle_axis_update = torch.zeros_like(p.bb_frames.t)  # store for grad retrieval later
    bb_angle_axis_update.requires_grad = True
    bb_r_update = axis_angle_to_matrix(bb_angle_axis_update)
    bb_frames_orig = p.bb_frames.r.clone().detach()
    bb_frames_r = torch.einsum("...ij,...jk -> ...ik", bb_r_update, bb_frames_orig)
    bb_frames_t = p.bb_frames.t.clone().detach()
    bb_frames_t.requires_grad = True
    bb_frames = Rigid(t=bb_frames_t, r=bb_frames_r, batch_size=p.bb_frames.batch_size)

    group_angle_axis_update = torch.zeros_like(p.group_frames.t)  # store for grad retrieval later
    group_angle_axis_update.requires_grad = True
    group_r_update = axis_angle_to_matrix(group_angle_axis_update)
    group_frames_orig = p.group_frames.r.clone().detach()
    group_frames_r = torch.einsum("...ij,...jk -> ...ik", group_r_update, group_frames_orig)
    group_frames_t = p.group_frames.t.clone().detach()
    group_frames_t.requires_grad = True
    group_frames = Rigid(t=group_frames_t, r=group_frames_r, batch_size=p.group_frames.batch_size)

    torsions = p.torsions.clone().detach()
    torsions.requires_grad = True

    p2 = p.evolve(bb_frames=bb_frames, group_frames=group_frames, torsions=torsions)

    return p2, bb_angle_axis_update, group_angle_axis_update


def _remove_grad(p):
    """Remove grad from ProteinBBT instance."""
    p.bb_frames.t = p.bb_frames.t.detach().clone()
    p.bb_frames.r = p.bb_frames.r.detach().clone()
    p.group_frames.t = p.group_frames.t.detach().clone()
    p.group_frames.r = p.group_frames.r.detach().clone()
    p.torsions = p.torsions.detach().clone()

    return p


def _get_grad(p, global_frames, global_frames_mask, bb_angle_axis_update, group_angle_axis_update):
    """Compute grads for ProteinBBT instance."""
    group_index = p.topology.group_index
    bb_frames_mask = p.bb_mask.to(p.bb_frames.t.dtype)

    # bb_x
    bb_frames_t_grad = p.bb_frames.t.grad.detach().clone()
    # bb_frames_t_grad_mean = masked_scatter_mean(bb_frames_t_grad, bb_frames_mask, group_index, dim=1)
    # ic(bb_frames_t_grad_mean)  # not zero!?
    bb_frames_t_grad = subtract_masked_scatter_mean(bb_frames_t_grad, bb_frames_mask, group_index, dim=1)
    # bb_frames_t_grad_mean = masked_scatter_mean(bb_frames_t_grad, bb_frames_mask, group_index, dim=1)
    # ic(bb_frames_t_grad_mean)  # is zero

    # bb_r
    bb_frames_angle_axis_grad = bb_angle_axis_update.grad.detach().clone()

    # group_x
    # need to accumulate "forces" on aggregation center for rigid body translation
    # TODO: compute bb_frames_t_grad from global_frames_bb_t_grad and compare to above
    global_frames_bb_t_grad = (global_frames.t.grad * global_frames_mask[..., None]).sum(dim=2)
    # com t grads = com mean of bb t frame grads. find mean within groups
    group_frames_t_grad = masked_scatter_mean(global_frames_bb_t_grad, bb_frames_mask, group_index, dim=1)
    # need to center com t grads
    mask = (scatter(bb_frames_mask, group_index, dim=1, dim_size=group_index.size(1), reduce="sum") > 0).to(
        group_frames_t_grad.dtype
    )
    group_frames_t_grad_mean = (group_frames_t_grad * mask[..., None]).sum(dim=1, keepdim=True) / mask.sum(
        dim=1, keepdim=True
    )[..., None]
    group_frames_t_grad = group_frames_t_grad - group_frames_t_grad_mean
    # gather to group level
    group_frames_t_grad = group_frames_t_grad.gather(1, index=einops.repeat(group_index, "... -> ... 3"))
    # # compare this to computing from p.group_frames.t.grad directly
    # group_frames_t_grad_ = masked_scatter_mean(p.group_frames.t.grad, bb_frames_mask, group_index, dim=1)
    # group_frames_t_grad_mean_ = group_frames_t_grad_[:, :2].mean(dim=1, keepdim=True)
    # group_frames_t_grad_ = group_frames_t_grad_ - group_frames_t_grad_mean_
    # # they are the same
    # # ic(group_frames_t_grad[0], group_frames_t_grad_[0])

    # group_r
    group_angle_axis_grad = group_angle_axis_update.grad.detach().clone()
    # Mean seems to be more stable than sum
    group_angle_axis_grad = masked_scatter_mean(group_angle_axis_grad, bb_frames_mask, group_index, dim=1)
    # gather to group level
    group_angle_axis_grad = group_angle_axis_grad.gather(1, index=einops.repeat(group_index, "... -> ... 3"))

    # torsions
    torsions_grad = p.torsions.grad.detach().clone() * p.torsions_mask

    return bb_frames_t_grad, bb_frames_angle_axis_grad, group_frames_t_grad, group_angle_axis_grad, torsions_grad


def get_protein_bbt_grad(p: ProteinBBT, *funcs):
    """Compute grad for ProteinBBT instance wrt given functions.

    Parameters
    ----------
    p : ProteinBBT
        ProteinBBT instance
    funcs : callable
        Functions that take ProteinBBT instance and precomputed atom_wide_data, atom_wide_mask and returns loss

    """
    # create a ProteinBBT with grads enabled and save the extra variables from which grads will be computed

    p, bb_angle_axis_update, group_angle_axis_update = _evolve_to_enable_grad(p)

    global_frames, global_frames_mask = p.global_frames

    # compute atom_wide and loss
    atom_wide_data, atom_wide_mask = p.bbt_xyz_atom_wide
    atom_wide_mask = atom_wide_mask[..., 0]  # [B, L, naw]
    loss = 0.0
    for func in funcs:
        loss_ = func(p, atom_wide_data, atom_wide_mask)
        loss = loss + loss_
    loss.backward()

    # compute grads
    grads = _get_grad(
        p, global_frames, global_frames_mask, bb_angle_axis_update, group_angle_axis_update
    )

    # TODO: investigate the sources of nans
    # tends to happen when something about protein topology is wrong
    bb_frames_t_grad, bb_frames_angle_axis_grad, group_frames_t_grad, group_angle_axis_grad, torsions_grad = [
        torch.where(torch.isnan(x), torch.zeros_like(x), x) for x in grads
    ]

    batch_size = (p.B, p.L)
    return ProteinBBTTangent(
        bb_frame_tangents=RigidTangent(t=bb_frames_t_grad, r=bb_frames_angle_axis_grad, batch_size=batch_size),
        group_frame_tangents=RigidTangent(t=group_frames_t_grad, r=group_angle_axis_grad, batch_size=batch_size),
        torsion_tangents=torsions_grad,
        batch_size=batch_size,
    )
