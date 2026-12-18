from abc import abstractmethod
from typing import Union

import einops
import optree
import torch
from torch import Tensor

from cadense import (
    ModelingTask,
    ProteinBBT,
    ProteinBBTTangent,
    residue_type_to_ideal_torsions_mask,
)
from cadense.dynamics import ProteinBBTDynamics
from cadense.model import MultiTrackBlockInput


class GenerativeModelLoss(torch.nn.Module):
    """Class that computes losses for generative models for all dofs and blocks.

    Parameters
    ----------
    num_mt_blocks : int
        Number of readout blocks in the model, which is equal to
        the number of output predictions per model forward pass.
    loss_weights_dof : dict[str, float]
        Weights for each dof.
    loss_weights_block : list[float]
        Weights per block. By convention, these should sum to 1.0.
    """

    def __init__(self, num_mt_blocks: int, loss_weights_dof: dict[str, float], loss_weights_block: list[float]):
        super(GenerativeModelLoss, self).__init__()
        self.num_mt_blocks = num_mt_blocks
        self.loss_weights_dof = loss_weights_dof
        self.loss_weights_block = loss_weights_block

    def __post_init__(self):
        """Check that loss weights are properly set."""
        assert self.num_mt_blocks == len(self.loss_weights_block)
        assert self.num_mt_blocks == len(self.loss_weights_dof.values())
        assert sum(self.loss_weights_block) == 1.0, "By convention, block weights should sum to 1.0"

    def _get_masks(
        self,
        ground_truth_protein: ProteinBBT,
        ground_truth_residue_type: torch.masked.MaskedTensor,
        task: ModelingTask,
        t: Tensor,
    ) -> dict[str, Tensor]:
        """Get mask for the loss computation."""
        # NOTE: apply zero loss if keep fixed. Is this the right thing to do?
        mask_bb = (ground_truth_protein.bb_mask & ~task.res_bb_keep_fixed.get_data()).type(t.dtype)  # [B, L]

        # apply zero loss if keep fixed. Is this the right thing to do?
        # if there is only one group in the system, apply zero loss
        mask_group_mask = task.resgrpcom_keep_fixed.get_mask()  # [B, G]
        num_non_masked_groups_is_1 = mask_group_mask.sum(dim=-1) == 1  # [B]
        mask_group = ~task.resgrpcom_keep_fixed.get_data()
        mask_group[num_non_masked_groups_is_1] = False

        # for torsions, mask both missing due to residue type and due to missing atoms in GT
        # TODO: improve over this scheme? one option to try is making the target scores equal to zero
        # if keep_fixed is set True
        mask_torsion = ground_truth_protein.torsions_mask & residue_type_to_ideal_torsions_mask(
            ground_truth_residue_type
        )  # [B, L, 5]
        mask_torsion = mask_torsion & ~task.res_sc_keep_fixed.get_data()[..., None]
        mask_torsion = mask_torsion.type(t.dtype)

        return {"bb": mask_bb, "group": mask_group, "torsions": mask_torsion}

    def _count_unmasked(self, masks: dict[str, Tensor]) -> dict[str, Tensor]:
        """Count the number of unmasked elements in each mask."""
        # NOTE: clamp to prevent division by zero
        return {k: einops.reduce(v, "b ... -> b", "sum").clamp(min=1) for k, v in masks.items()}

    def _detach_block_losses(
        self, losses: dict[str, Tensor | dict[str, Tensor]]
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        """Detach block losses for reporting, except for total loss."""
        for block_losses in losses.values():
            if isinstance(block_losses, dict):
                for dof, loss in block_losses.items():
                    block_losses[dof] = loss.detach()
        return losses

    @abstractmethod
    def forward(
        self,
        model_outputs: list[tuple[MultiTrackBlockInput, Union[ProteinBBTTangent, None]]],
        ground_truth_tangent: ProteinBBTTangent,
        ground_truth_protein: ProteinBBT,
        ground_truth_residue_type: torch.masked.MaskedTensor,
        task: ModelingTask,
        dynamics: ProteinBBTDynamics,
        t: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Compute loss for generative models.

        The loss should be computed for each dof and block separately.
        Each subclass will take a subset of input ground truth data and
        compare it with the model outputs.

        Parameters
        ----------
        model_outputs
            list of model outputs for each readout block.
        ground_truth_tangent
            Ground truth tangent vectors such as scores or VF.
        ground_truth_protein
            Ground truth protein structure.
        ground_truth_residue_type
            Residue types for determining torsion masks that are due to
            residue identities.
        task
            Modeling task.
        dynamics
            Protein dynamics module.
        t
            Time points.
        """


class ScoreMatchingLossDirect(GenerativeModelLoss):
    """Use this loss for score matching models, where the model directly predicts the score."""

    def __init__(
        self,
        num_mt_blocks: int,
        loss_weights_dof: dict[str, float],
        loss_weights_block: list[float],
        use_whitened_bb_t_loss: bool = False,
    ):
        super(ScoreMatchingLossDirect, self).__init__(num_mt_blocks, loss_weights_dof, loss_weights_block)
        # Accept the disabled option saved in historical loss factories.
        if use_whitened_bb_t_loss:
            raise ValueError("The whitened backbone translation loss has been removed.")

    def forward(
        self,
        model_outputs: list[tuple[MultiTrackBlockInput, Union[ProteinBBTTangent, None]]],
        ground_truth_tangent: ProteinBBTTangent,
        ground_truth_protein: ProteinBBT,
        ground_truth_residue_type: torch.masked.MaskedTensor,
        task: ModelingTask,
        dynamics: ProteinBBTDynamics,
        t: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Compute loss for direct score prediction models.

        Report losses for each dof and block separately, as well as the total loss.
        """
        # compute loss weight
        expected_score_norm = dynamics.expected_score_norm(t)  # [B, L] ProteinBBTCoefficients

        # prevent underflow
        expected_score_norm = optree.tree_map(lambda x: x.clamp(min=1e-6), expected_score_norm, namespace="tensordict")

        loss_weights_all_dofs = expected_score_norm**-2.0

        # compute masks
        masks = self._get_masks(ground_truth_protein, ground_truth_residue_type, task, t)
        n_unmasked = self._count_unmasked(masks)

        losses = {}
        loss_total = 0.0
        for i, (mt, preds) in enumerate(model_outputs):
            # ---- compute loss for each dof
            losses[f"block{i}"] = {}

            # no reduction yet, since we need to apply masks
            losses_all_dofs = loss_weights_all_dofs * (ground_truth_tangent - preds) ** 2.0

            # bb rx
            # NOTE: apply zero loss if keep fixed. Is this the right thing to do?
            losses[f"block{i}"]["bb_x"] = (losses_all_dofs.bb_frame_tangents.t.sum(-1) * masks["bb"]).sum(
                dim=-1
            ) / n_unmasked["bb"]

            losses[f"block{i}"]["bb_r"] = (losses_all_dofs.bb_frame_tangents.r.sum(-1) * masks["bb"]).sum(
                dim=-1
            ) / n_unmasked["bb"]

            # group rx
            # TODO: apply zero loss if keep fixed. Is this the right thing to do?
            # TODO: if there is only one group in the system, apply zero loss?
            group_frames_losses_dense, group_frames_losses_dense_mask = losses_all_dofs.get_group_frame_tangents_dense(
                ground_truth_protein.topology.group_index,
                bb_mask=ground_truth_protein.bb_mask,
                max_num_groups=dynamics.max_num_groups,
            )

            # Combine group keep fixed mask with scattered group mask
            mask_group = (group_frames_losses_dense_mask & masks["group"]).type(t.dtype)  # [B, G]
            n_group = mask_group.sum(dim=-1).clamp(min=1)  # avoid division by zero

            losses[f"block{i}"]["group_x"] = (group_frames_losses_dense.t.sum(-1) * mask_group).sum(
                dim=-1
            ) / n_group
            losses[f"block{i}"]["group_r"] = (group_frames_losses_dense.r.sum(-1) * mask_group).sum(
                dim=-1
            ) / n_group

            # torsions
            losses[f"block{i}"]["torsions"] = (
                einops.reduce(losses_all_dofs.torsion_tangents * masks["torsions"], "b l t -> b", "sum")
                / n_unmasked["torsions"]
            )

            # ---- total loss accumulates over all dofs, with proper dof weights and scaling
            loss_block = sum(
                v * self.loss_weights_dof[k] for k, v in losses[f"block{i}"].items()
            )

            # grad flows
            loss_total = loss_total + self.loss_weights_block[i] * loss_block

        losses["total"] = loss_total

        losses = self._detach_block_losses(losses)

        return losses
