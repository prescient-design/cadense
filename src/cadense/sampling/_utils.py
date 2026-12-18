import functools

import torch
from torch.masked import MaskedTensor

from cadense import (
    ModelingAuxData,
    ModelingTask,
    ProteinBBT,
    ProteinBBTTangent,
    Rigid,
    RigidTangent,
)
from cadense.dynamics import ProteinBBTDynamics
from cadense.geometry import axis_angle_to_matrix, center_angle
from cadense.model import MultiTrackBlockInput


def euler_step(tangent: ProteinBBTTangent, protein: ProteinBBT) -> ProteinBBT:
    """Euler integration step for protein dynamics."""
    bb_rigid = rigid_euler_step(tangent.bb_frame_tangents, protein.bb_frames)
    group_rigid = rigid_euler_step(tangent.group_frame_tangents, protein.group_frames)
    new_torsion = center_angle(protein.torsions + tangent.torsion_tangents)

    new_protein = protein.clone()
    new_protein.set("bb_frames", bb_rigid)
    new_protein.set("group_frames", group_rigid)
    new_protein.set("torsions", new_torsion)

    return new_protein


def rigid_euler_step(tangent: RigidTangent, rigid: Rigid) -> Rigid:
    """Euler integration step for rigid dynamics."""
    updated_r = axis_angle_to_matrix(tangent.r) @ rigid.r
    updated_t = tangent.t + rigid.t

    rigid = rigid.clone()
    rigid.set("r", updated_r)
    rigid.set("t", updated_t)
    return rigid


def zero_out_groundtruth_data(protein: ProteinBBT) -> ProteinBBT:
    """Return a new `ProteinBBT`, where translations and torsions are set to zero, and rotations are set to the identity."""
    zeroed_protein = protein.clone()

    zeroed_protein.set("bb_frames", _zero_out_rigid(protein.bb_frames))
    zeroed_protein.set("group_frames", _zero_out_rigid(protein.group_frames))
    zeroed_protein.set("torsions", torch.zeros_like(protein.torsions))

    return zeroed_protein


def _zero_out_rigid(rigid: Rigid) -> Rigid:
    """Return a new `Rigid`, where translations are set to zero and rotations are set to the identity."""
    zero_rigid = rigid.clone()

    zero_rigid.set("t", torch.zeros_like(rigid.t))

    identity_rotations = torch.eye(3, device=rigid.r.device, dtype=rigid.r.dtype).expand(*rigid.r.shape)
    if isinstance(rigid.r, MaskedTensor):
        identity_rotations = MaskedTensor(identity_rotations, rigid.r.get_mask())
    zero_rigid.set("r", identity_rotations)

    return zero_rigid


@functools.singledispatch
def zero_like_tangent(input: ProteinBBTTangent) -> ProteinBBTTangent:
    return ProteinBBTTangent(
        bb_frame_tangents=RigidTangent(
            t=torch.zeros_like(input.bb_frame_tangents.t),
            r=torch.zeros_like(input.bb_frame_tangents.r),
            batch_size=input.batch_size,
        ),
        group_frame_tangents=RigidTangent(
            t=torch.zeros_like(input.group_frame_tangents.t),
            r=torch.zeros_like(input.group_frame_tangents.r),
            batch_size=input.batch_size,
        ),
        torsion_tangents=torch.zeros(input.torsion_tangents.shape, device=input.torsion_tangents.device),
        batch_size=input.batch_size,
    )


@zero_like_tangent.register
def _(input: ProteinBBT) -> ProteinBBTTangent:
    device = input.torsions.device
    return ProteinBBTTangent(
        bb_frame_tangents=RigidTangent(
            t=torch.zeros_like(input.bb_frames.t),
            r=torch.zeros(input.bb_frames.r.shape[:-1], device=device),
            batch_size=input.batch_size,
        ),
        group_frame_tangents=RigidTangent(
            t=torch.zeros_like(input.group_frames.t),
            r=torch.zeros(input.group_frames.r.shape[:-1], device=device),
            batch_size=input.batch_size,
        ),
        torsion_tangents=torch.zeros(input.torsions.shape, device=device),
        batch_size=input.batch_size,
    )


def edm_discretization(n_steps: int, t_min: float = 0.0, t_max: float = 1.0, rho: int = 1):
    inv_rho = 1 / rho
    steps = torch.arange(n_steps)
    timesteps = (t_max**inv_rho + (t_min**inv_rho - t_max**inv_rho) * steps / (n_steps - 1)) ** rho
    return timesteps


class GroundTruthScoreEstimator(torch.nn.Module):
    def __init__(self, ground_truth: ProteinBBT, dynamics: ProteinBBTDynamics):
        super().__init__()
        self.ground_truth = ground_truth.clone().detach()
        self.dynamics = dynamics
        self.residue_types = ground_truth.residue_type_logits.argmax(dim=-1)
        self.mt = MultiTrackBlockInput(
            z0d=None,
            z1d=None,
            z2d=None,
            f_bb=None,
            f_com=None,
            p=ground_truth.clone().detach(),
            t=torch.ones(ground_truth.batch_size[:1], device=ground_truth.device),
            batch_size=ground_truth.batch_size[:1],
        )
        # create dummy MultiTrackBlockInput

    def input_conditioner(self, batch: ProteinBBT, aux: ModelingAuxData, task: ModelingTask, uncropped_seqs=None):
        return self.mt, None

    def forward(self, mt, mt_base, protein_t, task, t, mt_prev):
        score = self.dynamics.score(self.ground_truth, protein_t, t, residue_types=self.residue_types)
        return None, score


class NoisyGroundTruthScoreEstimator(GroundTruthScoreEstimator):
    def __init__(
        self, ground_truth: ProteinBBT, dynamics: ProteinBBTDynamics, perturbation_noise_level: float = 0.01
    ):
        super().__init__(ground_truth, dynamics)
        self.perturbation_noise_level = perturbation_noise_level

    def forward(self, mt, mt_base, protein_t, task, t, mt_prev):
        noisy_protein = self.dynamics.sample_conditional(
            self.ground_truth, self.perturbation_noise_level * torch.ones_like(t)
        )
        noisy_score = self.dynamics.score(noisy_protein, protein_t, t, residue_types=self.residue_types)
        return None, noisy_score
