from typing import Optional

import torch
from torch import BoolTensor, Tensor
from torch.masked.maskedtensor.core import MaskedTensor

from cadense import ModelingAuxData, ProteinBBT, Rigid, RigidTangent, RigidTangentCoefficient
from cadense.utils import unsqueeze_and_expand

from ._dynamics import Dynamics


class RigidDynamics(Dynamics[Rigid, RigidTangent, RigidTangentCoefficient]):
    def __init__(
        self,
        dynamics_t: Optional[Dynamics] = None,
        dynamics_r: Optional[Dynamics] = None,
    ):
        super().__init__()
        self.dynamics_t = dynamics_t
        self.dynamics_r = dynamics_r

    def set_modeling_task(
        self,
        noise_levels: MaskedTensor,
        keep_fixed: MaskedTensor,
        p: Optional[ProteinBBT] = None,
        aux: Optional[ModelingAuxData] = None,
        **kwargs,
    ) -> None:
        self.batch_size = noise_levels.shape[:2]
        self.dynamics_t.set_modeling_task(noise_levels, keep_fixed, p=p, aux=aux, **kwargs)
        self.dynamics_r.set_modeling_task(noise_levels, keep_fixed)

    def diffusion(self, t: Tensor, **kwargs) -> RigidTangentCoefficient:
        if self.dynamics_t is not None:
            t_diffusion = self.dynamics_t.diffusion(t, **kwargs)
        else:
            t_diffusion = torch.zeros(self.batch_size, device=t.device)

        if self.dynamics_r is not None:
            r_diffusion = self.dynamics_r.diffusion(t, **kwargs)
        else:
            r_diffusion = torch.zeros(self.batch_size, device=t.device)

        return RigidTangentCoefficient(
            t=t_diffusion,
            r=r_diffusion,
            batch_size=self.batch_size,
        )  # type: ignore

    def drift(self, time_t_features: Rigid, t: Tensor, **kwargs) -> RigidTangent:
        time_t_translation = time_t_features.t
        time_t_rotation = time_t_features.r

        if self.dynamics_t is not None:
            t_drift = self.dynamics_t.drift(time_t_translation, t, **kwargs)
        else:
            t_drift = torch.zeros_like(time_t_translation)

        if self.dynamics_r is not None:
            r_drift = self.dynamics_r.drift(time_t_rotation, t, **kwargs)
        else:
            # `time_t_rotation` has shape `[..., 3, 3]`, but the drift is an axis-angle vector
            # of shape `[..., 3]`, so we need to remove the last dimension.
            r_drift = torch.zeros_like(time_t_rotation[..., 0])

        return RigidTangent(t=t_drift, r=r_drift, batch_size=self.batch_size)  # type: ignore

    def score(
        self, time_0_features: Rigid, time_t_features: Rigid, t: Tensor, mask: BoolTensor, **kwargs
    ) -> RigidTangent:
        time_0_translation = time_0_features.t
        time_0_rotation = time_0_features.r
        time_t_translation = time_t_features.t
        time_t_rotation = time_t_features.r

        if self.dynamics_t is not None:
            t_score = self.dynamics_t.score(time_0_translation, time_t_translation, t, mask=mask, **kwargs)
        else:
            t_score = torch.zeros_like(time_t_translation)

        if self.dynamics_r is not None:
            r_score = self.dynamics_r.score(time_0_rotation, time_t_rotation, t, **kwargs)
        else:
            r_score = torch.zeros_like(time_t_rotation)[..., 0]

        return RigidTangent(t=t_score, r=r_score, batch_size=self.batch_size)  # type: ignore

    def sample_noise(self, std: RigidTangentCoefficient, mask: BoolTensor, **kwargs) -> RigidTangent:
        if self.dynamics_t is not None:
            t_noise = self.dynamics_t.sample_noise(std.t, mask=mask, **kwargs)
        else:
            t_noise = unsqueeze_and_expand(torch.zeros_like(std.t), torch.Size((*std.t.shape, 3)))

        if self.dynamics_r is not None:
            r_noise = self.dynamics_r.sample_noise(std.r, **kwargs)
        else:
            r_noise = unsqueeze_and_expand(torch.zeros_like(std.r), torch.Size((*std.r.shape, 3)))

        return RigidTangent(
            t=t_noise,
            r=r_noise,
            batch_size=self.batch_size,
        )  # type: ignore

    def sample_conditional(self, time_0_features: Rigid, t: Tensor, mask: BoolTensor, **kwargs) -> Rigid:
        time_0_translation = time_0_features.t
        time_0_rotation = time_0_features.r

        if self.dynamics_t is not None:
            t_sample = self.dynamics_t.sample_conditional(time_0_translation, t, mask=mask, **kwargs)
        else:
            t_sample = time_0_translation

        if self.dynamics_r is not None:
            r_sample = self.dynamics_r.sample_conditional(time_0_rotation, t, **kwargs)
        else:
            r_sample = time_0_rotation

        return Rigid(t=t_sample, r=r_sample, batch_size=self.batch_size)  # type: ignore

    def expected_score_norm(self, t: Tensor, **kwargs) -> RigidTangentCoefficient:
        if self.dynamics_t is not None:
            t_expected_score_norm = self.dynamics_t.expected_score_norm(t, **kwargs)
        else:
            t_expected_score_norm = torch.zeros(self.batch_size, device=t.device)

        if self.dynamics_r is not None:
            r_expected_score_norm = self.dynamics_r.expected_score_norm(t, **kwargs)
        else:
            r_expected_score_norm = torch.zeros(self.batch_size, device=t.device)

        return RigidTangentCoefficient(
            t=t_expected_score_norm,
            r=r_expected_score_norm,
            batch_size=self.batch_size,
        )  # type: ignore

    def low_temp_coeffs(self, t: Tensor, psi: Tensor, lambda_0: Tensor, **kwargs) -> RigidTangentCoefficient:
        if self.dynamics_t is not None:
            t_low_temp_coeffs = self.dynamics_t.low_temp_coeffs(t, psi, lambda_0, **kwargs)
        else:
            t_low_temp_coeffs = torch.zeros(self.batch_size, device=t.device)

        if self.dynamics_r is not None:
            r_low_temp_coeffs = self.dynamics_r.low_temp_coeffs(t, psi, lambda_0, **kwargs)
        else:
            r_low_temp_coeffs = torch.zeros(self.batch_size, device=t.device)

        return RigidTangentCoefficient(
            t=t_low_temp_coeffs,
            r=r_low_temp_coeffs,
            batch_size=self.batch_size,
        )  # type: ignore
