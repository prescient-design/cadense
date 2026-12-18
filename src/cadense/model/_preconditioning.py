import math
import torch
from torch import nn

from cadense import (
    ProteinBBT,
    ProteinBBTTangent,
    ProteinBBTTangentCoefficient,
)
from cadense.dynamics import ProteinBBTDynamics
from cadense.model._multitrack_io import MultiTrackBlockInput


class ScorePreconditioner(nn.Module):
    """Preconditioner for direct score prediction models."""

    def __init__(self, denoise_logits: bool = False):
        super(ScorePreconditioner, self).__init__()
        self.denoise_logits = denoise_logits

    def _get_scales(
        self, pt: ProteinBBT, dynamics: ProteinBBTDynamics, t: torch.Tensor
    ) -> ProteinBBTTangentCoefficient:
        expected_score_norm = dynamics.expected_score_norm(t)  # [B, L] ProteinBBTTangentCoefficients

        # account for dimensionality of each score. inplace operation is not supported
        expected_score_norm.bb_frame_coefficient.t = expected_score_norm.bb_frame_coefficient.t / math.sqrt(3)
        expected_score_norm.bb_frame_coefficient.r = expected_score_norm.bb_frame_coefficient.r / math.sqrt(3)
        expected_score_norm.group_frame_coefficient.t = expected_score_norm.group_frame_coefficient.t / math.sqrt(3)
        expected_score_norm.group_frame_coefficient.r = expected_score_norm.group_frame_coefficient.r / math.sqrt(3)
        

        return expected_score_norm

    def forward(
        self,
        mt: MultiTrackBlockInput,
        preds: ProteinBBTTangent,
        dynamics: ProteinBBTDynamics,
    ) -> ProteinBBTTangent:
        """Scale model outputs to scores by scaling with expected score norm."""
        scaling = self._get_scales(mt.p, dynamics, mt.t)
        preds = scaling * preds
        return preds
