from typing import Optional

import torch
import torch.nn as nn

from cadense import (
    ModelingTask,
    ProteinBBTTangent,
    RigidTangent,
)
from cadense.model._multitrack_io import MultiTrackBlockInput
from cadense.model._preconditioning import ScorePreconditioner
from cadense.utils import masked_scatter_sum, scatter, subtract_masked_scatter_mean


def _com_projection_bb(x: torch.Tensor, mask: torch.Tensor, group_index: torch.Tensor) -> torch.Tensor:
    """
    Perform translation COM projection by resgroup.

    Parameters
    ----------
    x: torch.Tensor
        The input tensor.
        Shape [B, L, 3]
    mask: torch.Tensor
        The mask tensor.
        Shape [B, L]
    group_index: torch.Tensor
        The group index tensor.
        Shape [B, L]

    Returns
    -------
    torch.Tensor
        The projected tensor.
        Shape [B, L, 3]
    """
    x = subtract_masked_scatter_mean(x, mask, group_index, dim=1)

    return x


def _com_projection_com(x: torch.Tensor, mask: torch.Tensor, group_index: torch.Tensor) -> torch.Tensor:
    """
    Perform translation COM projection on all COMs.

    Parameters
    ----------
    x: torch.Tensor
        The input tensor.
        Shape [B, L, 3]
    mask: torch.Tensor
        The mask tensor.
        Shape [B, L]
    group_index: torch.Tensor
        The group index tensor.
        Shape [B, L]

    Returns
    -------
    torch.Tensor
        The projected tensor.
        Shape [B, L, 3]
    """
    with torch.no_grad():
        l = x.size()[1]
        dim = 1
        num = masked_scatter_sum(x, mask, group_index, dim)
        denom = scatter(mask, group_index, dim=dim, dim_size=l, reduce="sum")
        coms = num / denom[..., None]  # [B, L, 3]  mostly masked
        coms = torch.where(torch.isnan(coms), torch.zeros_like(coms), coms)

        # compute com of coms
        mask_com = (denom > 0).type(x.dtype)  # [B, L]  1 or 0, mostly 0s
        com_of_coms = (coms * mask_com[..., None]).sum(dim=-2, keepdim=True) / mask_com.sum(dim=-1, keepdim=True)[
            ..., None
        ]

    # subtract com of coms from inputs
    x = x - com_of_coms

    return x


class ScoreReadoutBlock(nn.Module):
    """Readout block for models that predict scores.

    Parameters
    ----------
    nc_s: int
        Number of scalar features of final output layer.
    nc_v: int
        Number of vector features of final output layer.
    preconditioner: Optional[Preconditioner]
        Preconditioner for tangent vector field readout.
        For example, used to scale predicted scores by expected score norm.

    Returns
    -------
    Tuple[MultiTrackBlockInput, ProteinBBTTangent]
        Passes through the original MultiTrackBlockInput and returns the predicted tangent vectors.
    """

    def __init__(
        self,
        nc_s: int,
        nc_v: int,
        preconditioner: Optional[ScorePreconditioner] = None,
    ):
        super(ScoreReadoutBlock, self).__init__()
        self.nc_s = nc_s
        self.nc_v = nc_v
        # define linear layers for bb and com
        # note: for scalars, we probably shouldn't add bias?
        # 2 = 1 translation + 1 rotation
        # todo: should pull these constants from constants.py
        self.linear_bb_scalar = nn.Linear(nc_s, 5, bias=False)
        self.linear_bb_vector = nn.Linear(nc_v, 2, bias=False)
        self.linear_com_vector = nn.Linear(nc_v, 2, bias=False)

        self.preconditioner = preconditioner

    def _inverse_rotate_bb_preds_by_group_frames(
        self,
        vectors: torch.Tensor,
        pt: ProteinBBTTangent,
    ) -> torch.Tensor:
        """Inverse rotate predicted vectors by group frames of the input protein.

        Parameters
        ----------
        vectors : torch.Tensor
            Predicted vectors. [B, L, 3, 2]
        pt
            Protein BBT  input to the model.

        Returns
        -------
        ProteinBBTTangent
            Rotated tangent.
        """
        vectors = torch.einsum("...ji,...jk->...ik", pt.group_frames.r, vectors)

        return vectors


    def forward(self, mt: MultiTrackBlockInput, task: ModelingTask, **kwargs) -> ProteinBBTTangent:
        """Forward pass for readout blocks shared between direct score/VF prediction and denoising models.

        Parameters
        ----------
        mt
            Multi-track block input for a model block.
        task
            Modeling task to apply keep_fixed masks to the outputs.
        """
        f_bb = mt.f_bb
        f_com = mt.f_com
        pt = mt.p  # bbt

        # written in general form compatible with different
        # data classes for steerable tensors
        s_bb = self.linear_bb_scalar(f_bb.get_features(l=0))  # [B, L, 5]
        v_bb = self.linear_bb_vector(f_bb.get_features(l=1))  # [B, L, 3, 2]
        v_com = self.linear_com_vector(f_com.get_features(l=1))  # [B, L, 3, 2]; note max_num_resgroup = L

        # inverse rotate the predicted vectors by group frames to bring them
        # into local frame of the residue group. applying this here handles
        # equivariance for both field matching and denoising tasks
        v_bb = self._inverse_rotate_bb_preds_by_group_frames(v_bb, pt)

        # slice to outputs for various dofs
        out_x_bb = v_bb[:, :, :, 0]  # [B, L, 3]
        out_r_bb = v_bb[:, :, :, 1]  # [B, L, 3]
        out_torsions = s_bb[:, :, :]  # [B, L, 5]
        out_x_com = v_com[:, :, :, 0]  # [B, L, 3]
        out_r_com = v_com[:, :, :, 1]  # [B, L, 3]

        # apply zero masking to the outputs where keep_fixed is True in the task
        # this is important since no special handling of fixed dofs is done in sampling
        dtype = out_x_bb.dtype
        mask_bb = (~task.res_bb_keep_fixed.get_data()).type(dtype)[..., None]
        out_x_bb = out_x_bb * mask_bb
        out_r_bb = out_r_bb * mask_bb
        mask_torsion = (~task.res_sc_keep_fixed.get_data()).type(dtype)[..., None]
        out_torsions = out_torsions * mask_torsion

        # TODO: for group frame, this is trickier to handle so not implemented yet
        # this is not a problem for now since we do not have any task that requires
        # fixing group frames
        # TODO: applying zero-out mask to bb translation before CoM projection
        # induces certain bias in the model. This should be investigated further.

        # ---- perform translation com projection by resgroup and on all coms
        # NOTE: when there is only 1 com group in whole system, then we do not train "docking"
        # NOTE: it's important that when projecting, subtracted quantities are
        # computed without grad, but the final result is computed with grad
        group_index = pt.topology.group_index
        mask_bb = pt.bb_mask.type(out_x_bb.dtype)
        out_x_bb = _com_projection_bb(out_x_bb, mask_bb, group_index)
        out_x_com = _com_projection_com(out_x_com, mask_bb, group_index)

        batch_size = mt.p.batch_size

        preds = ProteinBBTTangent(
            bb_frame_tangents=RigidTangent(out_x_bb, out_r_bb, batch_size=batch_size),
            group_frame_tangents=RigidTangent(out_x_com, out_r_com, batch_size=batch_size),
            torsion_tangents=out_torsions,
            batch_size=batch_size,
        )

        if self.preconditioner is not None:
            preds = self.preconditioner(mt, preds, **kwargs)

        return mt, preds
