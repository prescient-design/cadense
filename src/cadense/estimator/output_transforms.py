from abc import ABC, abstractmethod
from typing import Union

import torch

from cadense import ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics


class OutputTransformer(ABC, torch.nn.Module):
    """Class that transforms model outputs to appropriately scaled scores/VF."""

    def __init__(self):
        super(OutputTransformer, self).__init__()

    @abstractmethod
    def forward(
        self,
        pt: ProteinBBT,
        p_block: ProteinBBT,
        preds: Union[ProteinBBTTangent, None],
        dynamics: ProteinBBTDynamics,
        t: torch.Tensor,
    ) -> ProteinBBTTangent:
        """Transform model outputs to scores/VF.

        In general, expected batch shape is [B, L, ...]. Typically, only
        a subset of args are used in the transform pass, depending on the
        model type.

        Parameters
        ----------
        pt
            Protein input to the model block.
        p_block
            Protein output from the model block. In score prediction models,
            this should be the same as pt. In denoising models, this should be
            the denoised output.
        preds
            Model outputs. In score prediction models, this should be the
            tangent elements. In denoising models, this is None.
        t
            Time point
            Shape [B]
        dynamics
            Protein dynamics module.

        Returns
        -------
        ProteinBBTTangent
            Transformed model outputs representing scores or VFs.
        """


class ScoreOutputTransformer(OutputTransformer):
    """Output transformer for direct score prediction models."""

    def __init__(self):
        super(ScoreOutputTransformer, self).__init__()

    def forward(
        self,
        pt: ProteinBBT,
        p_block: ProteinBBT,
        preds: ProteinBBTTangent,
        dynamics: ProteinBBTDynamics,
        t: torch.Tensor,
    ) -> ProteinBBTTangent:
        """Identity transform for direct score prediction.

        NOTE: Scaling by expected score norm should be handled by Preconditioner
        """
        return preds


class DenoisingOutputTransformer(OutputTransformer):
    """Output transformer for denoising models."""

    def __init__(self):
        super(DenoisingOutputTransformer, self).__init__()

    def forward(
        self,
        pt: ProteinBBT,
        p_block: ProteinBBT,
        preds: Union[ProteinBBTTangent, None],
        dynamics: ProteinBBTDynamics,
        t: torch.Tensor,
    ) -> ProteinBBTTangent:
        """Transform denoised model outputs to scores/VF."""
        # NOTE: p_block contains denoised (t=0) estimates

        group_index = p_block.topology.group_index

        bb_0 = p_block.bb_frames
        group_0_dense, group_mask = p_block.get_group_frames_dense()
        torsions_0 = p_block.torsions

        bb_t = pt.bb_frames
        group_t_dense, _ = pt.get_group_frames_dense()
        torsions_t = pt.torsions

        bb_score = dynamics.dynamics_rigid_bb.score(bb_0, bb_t, t, mask=pt.bb_mask, group_index=group_index)
        torsion_score = dynamics.dynamics_torsions.score(
            torsions_0, torsions_t, t, mask=pt.torsions_mask, residue_types=pt.residue_type
        )
        group_score_dense = dynamics.dynamics_rigid_group.score(group_0_dense, group_t_dense, t, mask=group_mask)

        return ProteinBBTTangent.from_dense_group_frames(
            bb_frame_tangents=bb_score,
            group_frame_tangents_dense=group_score_dense,
            torsion_tangents=torsion_score,
            batch_size=p_block.batch_size,
            group_index=group_index,
        )
