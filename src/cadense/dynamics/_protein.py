from copy import deepcopy
from typing import Optional

import einops
import torch
from torch import BoolTensor, Tensor

from cadense import (
    ModelingAuxData,
    ModelingTask,
    ProteinBBT,
    ProteinBBTTangent,
    ProteinBBTTangentCoefficient,
)
from cadense.dynamics._dynamics import Dynamics
from cadense.dynamics._rigid import RigidDynamics
from cadense.geometry import axis_angle_to_matrix

_DEFAULT_RIGID_DYNAMICS = RigidDynamics()


class ProteinBBTDynamics(Dynamics[ProteinBBT, ProteinBBTTangent, ProteinBBTTangentCoefficient]):
    """Dynamics for ProteinBBT.

    TODO: Torsion dynamics expects masked tensors, but ProteinBBT has unmasked tensors.
    """

    def __init__(
        self,
        dynamics_rigid_bb: RigidDynamics = _DEFAULT_RIGID_DYNAMICS,
        dynamics_rigid_group: RigidDynamics = _DEFAULT_RIGID_DYNAMICS,
        dynamics_torsions: Optional[Dynamics] = None,
        max_num_groups: Optional[int] = None,
    ):
        super().__init__()
        self.dynamics_rigid_bb = dynamics_rigid_bb
        self.dynamics_rigid_group = dynamics_rigid_group
        self.dynamics_torsions = dynamics_torsions
        self.max_num_groups = max_num_groups
        self.batch_size = None

        # FIXME currently setting max_num_groups can cause an inconsistency in dynamics_rigid_group between
        # schedule.sigma(t) which has shape [B, G] which it receives through task noise levels
        # and time_0_features which has shape [B, dynamics.max_num_groups] from the scatter
        # in ProteinBBTDynamics
        assert self.max_num_groups is None, "setting max_num_groups is currently broken"

    def set_modeling_task(self, task: ModelingTask, p: ProteinBBT, aux: ModelingAuxData = None, **kwargs) -> None:
        # check max num groups
        topology = p.topology
        group_index = topology.group_index

        if self.max_num_groups is not None:
            assert group_index.max() < self.max_num_groups

        self.dynamics_rigid_bb.set_modeling_task(
            task.res_bb_noise_levels,
            task.res_bb_keep_fixed,
            p=p,
            aux=aux,
            group_index=group_index,  # FIXME compat
        )
        self.dynamics_rigid_group.set_modeling_task(task.resgrpcom_noise_levels, task.resgrpcom_keep_fixed, None)
        if self.dynamics_torsions is not None:
            self.dynamics_torsions.set_modeling_task(task.res_sc_noise_levels, task.res_sc_keep_fixed)
        self.batch_size = task.res_bb_noise_levels.shape[:2]
        self.topology = topology
        self.aux = aux

        # alternative solution to max_num_groups_problem
        # self.max_num_groups = task.resgrpcom_noise_levels.shape[1]

    def diffusion(self, t: Tensor, **kwargs) -> ProteinBBTTangentCoefficient:
        if self.dynamics_torsions is not None:
            torsion_diffusion = self.dynamics_torsions.diffusion(t, **kwargs)
        else:
            torsion_diffusion = torch.zeros(self.batch_size, device=t.device)

        return ProteinBBTTangentCoefficient.from_dense_group_frames(
            bb_frame_coefficient=self.dynamics_rigid_bb.diffusion(t, **kwargs),
            group_frame_coefficient_dense=self.dynamics_rigid_group.diffusion(t, **kwargs),
            torsion_coefficient=torsion_diffusion,
            group_index=self.topology.group_index_unmasked,
            batch_size=self.batch_size,
        )  # type: ignore

    def drift(self, time_t_features: ProteinBBT, t: Tensor, **kwargs) -> ProteinBBTTangent:
        time_t_bb = time_t_features.bb_frames
        time_t_group, _group_mask = time_t_features.get_group_frames_dense(max_num_groups=self.max_num_groups)
        time_t_torsions = time_t_features.torsions

        if self.dynamics_torsions is not None:
            torsion_drift = self.dynamics_torsions.drift(time_t_torsions, t, **kwargs)
        else:
            torsion_drift = torch.zeros_like(time_t_torsions)

        return ProteinBBTTangent.from_dense_group_frames(
            bb_frame_tangents=self.dynamics_rigid_bb.drift(time_t_bb, t, **kwargs),
            group_frame_tangents_dense=self.dynamics_rigid_group.drift(time_t_group, t, **kwargs),
            torsion_tangents=torsion_drift,
            group_index=self.topology.group_index_unmasked,
            batch_size=self.batch_size,
        )  # type: ignore

    def score(
        self,
        time_0_features: ProteinBBT,
        time_t_features: ProteinBBT,
        t: Tensor,
        residue_types: Tensor,
        **kwargs,
    ) -> ProteinBBTTangent:
        t0_group_index = time_0_features.topology.group_index.clone()
        t_group_index = time_t_features.topology.group_index.clone()
        assert (t0_group_index == t_group_index).all(), f"{t=} {t0_group_index=}, {t_group_index=}"
        assert (
            t0_group_index == self.topology.group_index
        ).all(), f"{t=} {t0_group_index=}, {self.topology.group_index=}"

        group_index = self.topology.group_index
        bb_mask = time_0_features.bb_mask

        time_0_bb = time_0_features.bb_frames
        time_0_group_dense, group_mask = time_0_features.get_group_frames_dense(max_num_groups=self.max_num_groups)
        time_0_torsions = time_0_features.torsions

        time_t_bb = time_t_features.bb_frames
        time_t_group_dense, _group_mask = time_t_features.get_group_frames_dense(max_num_groups=self.max_num_groups)
        time_t_torsions = time_t_features.torsions

        if self.dynamics_torsions is not None:
            torsion_score = self.dynamics_torsions.score(
                time_0_torsions,
                time_t_torsions,
                t,
                mask=time_0_features.torsions_mask,
                residue_types=residue_types,
                **kwargs,
            )
        else:
            torsion_score = torch.zeros_like(time_t_torsions)

        group_frames_score = self.dynamics_rigid_group.score(
            time_0_group_dense, time_t_group_dense, t, mask=group_mask, **kwargs
        )

        return ProteinBBTTangent.from_dense_group_frames(
            bb_frame_tangents=self.dynamics_rigid_bb.score(
                time_0_bb, time_t_bb, t, group_index=group_index, mask=bb_mask, **kwargs
            ),
            group_frame_tangents_dense=group_frames_score,
            torsion_tangents=torsion_score,
            group_index=self.topology.group_index_unmasked,
            batch_size=self.batch_size,
        )  # type: ignore

    def sample_noise(
        self, std: ProteinBBTTangentCoefficient, bb_mask: BoolTensor, **kwargs
    ) -> ProteinBBTTangent:
        group_index = self.topology.group_index

        if self.dynamics_torsions is not None:
            torsion_noise = self.dynamics_torsions.sample_noise(std.torsion_coefficient, **kwargs)
        else:
            torsion_noise = torch.zeros_like(std.torsion_coefficient).expand(*std.torsion_coefficient.shape, 5)

        dense_group_frame_std, group_mask = std.get_group_frame_coefficient_dense(
            group_index, bb_mask=bb_mask, max_num_groups=self.max_num_groups
        )
        group_frame_noise_dense = self.dynamics_rigid_group.sample_noise(
            dense_group_frame_std, mask=group_mask, **kwargs
        )

        return ProteinBBTTangent.from_dense_group_frames(
            bb_frame_tangents=self.dynamics_rigid_bb.sample_noise(
                std.bb_frame_coefficient, mask=bb_mask, **(kwargs | {"group_index": group_index})
            ),
            group_frame_tangents_dense=group_frame_noise_dense,
            torsion_tangents=torsion_noise,
            group_index=group_index,
            batch_size=self.batch_size,
        )  # type: ignore

    def sample_conditional(self, time_0_features: ProteinBBT, t: Tensor, **kwargs) -> ProteinBBT:
        time_0_bb = time_0_features.bb_frames
        time_0_group_dense, group_mask = time_0_features.get_group_frames_dense(max_num_groups=self.max_num_groups)
        time_0_torsions = time_0_features.torsions

        group_index = self.topology.group_index

        if self.dynamics_torsions is not None:
            torsion_sample = self.dynamics_torsions.sample_conditional(time_0_torsions, t, **kwargs)
        else:
            torsion_sample = time_0_torsions

        group_frames_sample_dense = self.dynamics_rigid_group.sample_conditional(
            time_0_group_dense, t, mask=group_mask, **kwargs
        )

        sample_protein = time_0_features.clone()

        # FIXME: need to use a proper mask for the bb_frames, but below does ot work.
        # time_0_bb.t = MaskedTensor(time_0_bb.t, unsqueeze_and_expand_as(time_0_features.bb_mask, time_0_bb.t))
        # bb_frames_sample = self.dynamics_rigid_bb.sample_conditional(time_0_bb, t, group_index=group_index, **kwargs)
        # bb_frames_sample.t = bb_frames_sample.t.get_data()
        # sample_protein.set(
        #     "bb_frames", bb_frames_sample
        # )
        sample_protein.set(
            "bb_frames",
            self.dynamics_rigid_bb.sample_conditional(
                time_0_bb, t, mask=time_0_features.bb_mask, group_index=group_index, **kwargs
            ),
        )
        sample_protein.set_group_frames_dense(group_frames_sample_dense)
        sample_protein.set("torsions", torsion_sample)

        return sample_protein

    def expected_score_norm(self, t: Tensor, **kwargs) -> ProteinBBTTangentCoefficient:
        if self.dynamics_torsions is not None:
            torsion_expected_score_norm = self.dynamics_torsions.expected_score_norm(t, **kwargs)
        else:
            torsion_expected_score_norm = torch.zeros(self.batch_size, device=t.device)

        group_frames_expected_score_norm_dense = self.dynamics_rigid_group.expected_score_norm(t, **kwargs)

        expected_score_norm = ProteinBBTTangentCoefficient.from_dense_group_frames(
            bb_frame_coefficient=self.dynamics_rigid_bb.expected_score_norm(t, **kwargs),  # [B, L]
            group_frame_coefficient_dense=group_frames_expected_score_norm_dense,  # [B, L]
            torsion_coefficient=torsion_expected_score_norm,  # [B, L]
            group_index=self.topology.group_index_unmasked,
            batch_size=self.batch_size,
        )  # type: ignore

        return expected_score_norm

    # TODO Make this fit with the new way of dealing with dense group frame representation

    def low_temp_coeffs(self, t: Tensor, **kwargs) -> ProteinBBTTangentCoefficient:
        group_frames_low_temp_coeffs = self.dynamics_rigid_group.low_temp_coeffs(t, **kwargs)  # Dense representation

        low_temp_scaling = ProteinBBTTangentCoefficient.from_dense_group_frames(
            bb_frame_coefficient=self.dynamics_rigid_bb.low_temp_coeffs(t, **kwargs),
            group_frame_coefficient_dense=group_frames_low_temp_coeffs,
            torsion_coefficient=self.dynamics_torsions.low_temp_coeffs(t, **kwargs),
            batch_size=self.batch_size,
            group_index=self.topology.group_index_unmasked,
        )
        return low_temp_scaling
