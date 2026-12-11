import math

import torch
from torch import BoolTensor, Tensor
from torch.masked import MaskedTensor

from cadense import get_pi_periodicity_mask
from cadense.distributions import WrappedNormal
from cadense.geometry import center_angle
from cadense.utils import unsqueeze_and_expand, unsqueeze_and_expand_as

from ._dynamics import Dynamics
from ._noise_schedule import VEGeometricNoiseSchedule


class TorsionDynamics(Dynamics[Tensor, Tensor, Tensor]):
    """TODO Docstring.

    Works with variance exploding schedules.
    """

    def __init__(self, schedule: VEGeometricNoiseSchedule, *args, **kwargs):
        super().__init__()
        self.schedule = schedule
        self.keep_fixed = None

    def set_modeling_task(self, noise_levels: MaskedTensor, keep_fixed: MaskedTensor, **kwargs) -> None:
        self.schedule.set_noise_levels(noise_levels)
        self.keep_fixed = keep_fixed

    def diffusion(self, t: Tensor, **kwargs) -> Tensor:
        return self._apply_keep_fixed_mask(self.schedule.g(t))

    def drift(self, time_t_features: Tensor, t: Tensor, **kwargs) -> Tensor:
        return torch.zeros_like(time_t_features)

    def score(
        self,
        time_0_torsion_angles: Tensor,  # [B, L, 5]
        time_t_torsion_angles: Tensor,  # [B, L, 5]
        t: Tensor,  # [B]
        residue_types: Tensor,  # [B, L]
        mask: BoolTensor,  # [B, L, 5]
    ) -> Tensor:
        sigma_t = self.schedule.sigma(t)  # [B, L]
        pi_periodicity_mask = get_pi_periodicity_mask(residue_types)

        distribution = WrappedNormal(loc=time_0_torsion_angles, scale=sigma_t[..., None])
        # We use that
        #   `WN_{\pi}(theta | \mu, \sigma) = WN_{2\pi}(2 \theta | 2 \mu , 2 \sigma)`
        # where `WN_{N \pi}` denotes the normal wrapped with period `N \pi`. This allows us
        # to handle pi-periodic torsions without any modifications to the WrappedNormal.
        distribution_wrapped_with_pi = WrappedNormal(
            loc=center_angle(time_0_torsion_angles * 2), scale=sigma_t[..., None] * 2
        )
        score = distribution.score(time_t_torsion_angles)
        # The factor of 2 arises due to the chain rule when we differentiate
        #   `WN_{2\pi}(2 \theta | 2 \mu , 2 \sigma)`
        #  wrt to \theta.
        shifted_score = distribution_wrapped_with_pi.score(center_angle(2 * time_t_torsion_angles)) * 2.0
        score = torch.where(pi_periodicity_mask, shifted_score, score)

        score *= mask

        return score

    def sample_noise(self, std: Tensor, **kwargs) -> Tensor:
        # `std` has shape `[B, L]` or `[B, L, 5]`
        # Returns shape `[B, L, 5]`

        # zero noise for fixed torsions
        std = self._apply_keep_fixed_mask(std)

        if len(std.shape) == 2:
            std = unsqueeze_and_expand(std, torch.Size((*std.shape, 5)))

        return std * torch.randn_like(std)

    def sample_conditional(
        self,
        time_0_features: Tensor,  # [B, L, 5]
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        sigma_t = self.schedule.sigma(t)

        # Assumption: dimensions of `sigma_t` are the same as the leading dimensions of `time_0_features`
        expanded_sigma_t = unsqueeze_and_expand_as(sigma_t, time_0_features)
        noise = self.sample_noise(expanded_sigma_t)

        noised_angles = time_0_features + noise

        return center_angle(noised_angles)

    def expected_score_norm(self, t: Tensor, **kwargs) -> Tensor:
        scale = self.schedule.sigma(t)
        loc = unsqueeze_and_expand(
            torch.zeros_like(scale),
            scale.shape + (3,),
        )  # dummy loc
        wrapped_normal = WrappedNormal(loc, scale)
        return wrapped_normal.expected_score_norm()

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
        sigma_t = torch.stack([schedule.sigma(t) for schedule in self.schedule.schedules], dim=-1)
        sigma_min = torch.stack([schedule.sigma(t=torch.zeros_like(t)) for schedule in self.schedule.schedules], dim=-1)
        sigma_max = torch.stack([schedule.sigma(t=torch.ones_like(t)) for schedule in self.schedule.schedules], dim=-1)

        t_scaled = torch.log(sigma_t / math.sqrt(lambda_0) / sigma_min) / torch.log(sigma_max / sigma_min)

        # NOTE: hack for expected input shape of t_scaled for expected_score_norm, while accounting for different scaled t's due to composite noise schedule
        # FIXME: JHL: to handle this more properly, a gather op over noise level should be performed.
        t_scaled = t_scaled[..., 0].clamp(min=0.0)

        lambda_t = self.expected_score_norm(t_scaled) / self.expected_score_norm(t)

        return lambda_t + lambda_0 * psi / 2.0
