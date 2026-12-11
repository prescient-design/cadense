import math

import torch
from torch import Tensor

from cadense.distributions import IsotropicGaussianSO3
from cadense.utils import unsqueeze_and_expand

from ._dynamics import Dynamics
from ._noise_schedule import CompositeNoiseSchedule


class SO3Dynamics(Dynamics[Tensor, Tensor, Tensor]):
    def __init__(self, schedule: CompositeNoiseSchedule, *args, **kwargs):
        super().__init__()
        self.schedule = schedule
        self.keep_fixed = None

    def set_modeling_task(self, noise_levels: Tensor, keep_fixed: Tensor, **kwargs) -> None:
        self.schedule.set_noise_levels(noise_levels)
        self.keep_fixed = keep_fixed

    def diffusion(self, t: Tensor, **kwargs) -> Tensor:
        return self._apply_keep_fixed_mask(self.schedule.g(t))

    def drift(
        self,
        time_t_features: Tensor,
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        # We assume variance exploding schedule. The drift is a zero axis-angle vector.
        return torch.zeros_like(time_t_features[..., 0])

    def log_prob(self, groupelem_t0: Tensor, groupelem_t: Tensor, t: Tensor, **kwargs) -> Tensor:
        scale = unsqueeze_and_expand(self.schedule.sigma(t) ** 2, groupelem_t0.shape[:-2])
        igso3 = IsotropicGaussianSO3(groupelem_t0, scale)
        return igso3.log_prob(groupelem_t, include_measure=False)

    def score(self, groupelem_t0: Tensor, groupelem_t: Tensor, t: Tensor, **kwargs) -> Tensor:
        # Do not modify expression for score; fixing op should be applied in sample noise
        # and the distribution should handle zero-scale elements gracefully.
        scale = unsqueeze_and_expand(self.schedule.sigma(t) ** 2, groupelem_t0.shape[:-2])
        igso3 = IsotropicGaussianSO3(groupelem_t0, scale)
        return igso3.score(groupelem_t)

    def sample_noise(self, std: Tensor, **kwargs) -> Tensor:
        std = unsqueeze_and_expand(std, torch.Size((*std.shape, 3)))
        # zero noise for fixed elements
        return torch.randn_like(std) * self._apply_keep_fixed_mask(std)

    def sample_conditional(
        self,
        time_0_features: Tensor,
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        scale = self.schedule.sigma(t) ** 2
        igso3 = IsotropicGaussianSO3(time_0_features, scale)
        samples = igso3.sample()
        # zero noise for fixed elements
        keep_fixed = self.keep_fixed.get_data()
        samples[keep_fixed] = time_0_features[keep_fixed]

        return samples

    def expected_score_norm(self, t: Tensor) -> Tensor:
        scale = self.schedule.sigma(t) ** 2
        loc = unsqueeze_and_expand(
            torch.zeros_like(scale),
            scale.shape
            + (
                3,
                3,
            ),
        )  # dummy loc
        igso3 = IsotropicGaussianSO3(loc, scale)
        exp_score_norm = igso3.expected_score_norm()

        return exp_score_norm

    def low_temp_coeffs(self, t: Tensor, psi: Tensor, lambda_0: Tensor, **kwargs) -> Tensor:
        r"""Compute low temperature scaling coefficients for the reverse dynamics.

        See Chroma SI Sec. C for details (https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06728-8/MediaObjects/41586_2023_6728_MOESM1_ESM.pdf).

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.
        psi
            `Equilibration rate` parameter for low-temperature sampling. See Chroma SI Sec. C for details.
        lambda_0
             Temperature scaling parameter for low-temperature sampling. See Chroma SI Sec. C for details.

        Returns
        -------
            A batch of low temperature scaling coefficients.
        """
        # TODO: generalize - this currently assumes a `VEGeometricNoiseSchedule` schedule
        sigma_t = torch.stack([schedule.sigma(t) for schedule in self.schedule.schedules], dim=-1)  # [B, num_schedules]
        sigma_min = torch.stack(
            [schedule.sigma(t=torch.zeros_like(t)) for schedule in self.schedule.schedules], dim=-1
        )  # [B, num_schedules]
        sigma_max = torch.stack(
            [schedule.sigma(t=torch.ones_like(t)) for schedule in self.schedule.schedules], dim=-1
        )  # [B, num_schedules]

        t_scaled = torch.log(sigma_t / math.sqrt(lambda_0) / sigma_min) / torch.log(
            sigma_max / sigma_min
        )  # [B, num_schedules]

        # NOTE: hack for expected input shape of t_scaled for expected_score_norm, while accounting for different scaled t's due to composite noise schedule
        # FIXME: JHL: to handle this more properly, a gather op over noise level should be performed.
        t_scaled = t_scaled[..., 0].clamp(min=0.0)

        lambda_t = self.expected_score_norm(t_scaled) / self.expected_score_norm(t)

        return lambda_t + lambda_0 * psi / 2.0
