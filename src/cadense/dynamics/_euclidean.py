import math
from typing import Optional

import torch
from torch import BoolTensor, Tensor
from torch.masked import MaskedTensor

from cadense import ModelingAuxData, ProteinBBT
from cadense.distributions import GroupedZeroCoMNormal, MaskedNormal, ZeroCoMNormal
from cadense.utils import (
    grouped_zero_com_projection,
    project_to_zero_com,
    unsqueeze_and_expand,
    unsqueeze_and_expand_as,
)

from ._dynamics import Dynamics
from ._noise_schedule import CompositeNoiseSchedule

EPSILON = 1e-6
_ZERO_COM_TOLERANCE = 5e-5


class EuclideanVPDynamics(Dynamics):
    r"""Euclidean variance preserving Gaussian diffusion dynamics.

    The forward process is sampled as:
    `p(x_t|x_0) = \mathcal{N}(\sqrt{1 - sigma**2} * x_0, sigma)`.

    As used in https://arxiv.org/pdf/2302.02277.pdf .

    Parameters
    ----------
    schedule
        Noise schedule for the diffusion dynamics.
    keep_fixed
        Masked tensor indicating which elements of the input should be kept fixed during sampling.
        Not used if it is set to `None`.
    scale
        Scaling factor for isotropic noise std for the diffusion dynamics, default is 1.0.
        Note that this scale is applied directly to the standard deviation of the Gaussian
        distribution in VP, where the same effect cannot be achieved by tuning the noise schedule.
    """

    def __init__(
        self,
        schedule: CompositeNoiseSchedule,
        scale: float = 1.0,
        use_polymer_diffusion: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        # Historical checkpoint configs include this argument even when disabled.
        if use_polymer_diffusion:
            raise ValueError("This configuration requires polymer diffusion, which has been removed.")
        self.schedule = schedule
        self.keep_fixed = None
        self.scale = scale

    def set_modeling_task(
        self,
        noise_levels: torch.masked.MaskedTensor,
        keep_fixed: torch.masked.MaskedTensor,
        p: Optional[ProteinBBT] = None,
        aux: Optional[ModelingAuxData] = None,
        **kwargs,
    ) -> None:
        """
        Set modeling task for the dynamics.

        User should call this method before using the dynamics for sampling, scoring, etc.
        """
        self.schedule.set_noise_levels(noise_levels)
        self.keep_fixed = keep_fixed

    def gaussian_distribution(
        self,
        loc: Tensor,
        scale: Tensor,
        mask: BoolTensor,
        distribution_kwargs: Optional[dict] = None,
        **kwargs,
    ) -> MaskedNormal:
        if distribution_kwargs is None:
            distribution_kwargs = {}

        return MaskedNormal(loc, scale, mask, **distribution_kwargs)

    def diffusion(self, t: Tensor, **kwargs) -> Tensor:
        r"""Diffusion Tensor `g(t) = \\sqrt{\beta(t)}` for the given `t` as in framediff (Appendix I.3).

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `B` diffusion Tensors. Tensor of shape `[B, M]`.
        """
        return self.scale * self._apply_keep_fixed_mask(torch.sqrt(self.schedule.beta(t)))

    def drift(
        self,
        time_t_features: Tensor,
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        r"""Feature drift `f(x,t) = -0.5 \beta(t) * x` for time `t` and features `x` as in framediff (Appendix I.3).

        Parameters
        ----------
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` drift Tensors.
        """
        # FIXME: the application of keep_fixed mask is not consistent with CoM projection
        # that is performed on the score. So code is valid only for when keep_fixed is all
        # True or all False.
        drift = -0.5 * self.schedule.beta(t)[..., None] * time_t_features
        return self._apply_keep_fixed_mask(drift)

    def score(
        self,
        time_0_features: Tensor,
        time_t_features: Tensor,
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        r"""Compute score `s(x_t) = \nabla \\log(p(x_t|x_0) = - (x_t - \\sqrt{1 - \\sigma^2} x_0) / \\sigma^2` at time step `t`.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` scores.
        """
        # Do not modify expression for score; fixing op should be applied in sample noise
        sigma = self.schedule.sigma(t)[..., None]
        score = -(time_t_features - torch.sqrt(1 - sigma**2) * time_0_features) / ((self.scale * sigma) ** 2 + EPSILON)

        return score

    def log_prob(
        self,
        time_0_features: Tensor,
        time_t_features: Tensor,
        t: Tensor,
        **kwargs,
    ) -> Tensor:
        r"""Compute log probability `log p(x_t|x_0) = -0.5 * (x_t - \sqrt{1 - \sigma^2} x_0)^2 / \sigma^2` at time step `t`.

        Note there is no normalization constant in the log probability and no reduction
        over the length dimension.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` probs.
        """
        sigma = self.schedule.sigma(t)[..., None]
        log_prob = -0.5 * ((time_t_features - torch.sqrt(1 - sigma**2) * time_0_features) / (self.scale * sigma)) ** 2

        return log_prob.sum(dim=-1)

    def sample_noise(self, std: Tensor, mask: BoolTensor, **kwargs) -> Tensor:
        r"""Sample noise from prior distribution `p(x_t) = \mathcal{N}(0, 1)` for Brownian motion.

        Parameters
        ----------
        std
            A batch of `[B, M]` standard deviations. Tensor of shape `[B, M]`.

        Returns
        -------
            A batch of `[B, M, 3]` samples from the Lie algebra.
        """
        std = unsqueeze_and_expand(std, std.shape + (3,))
        loc = torch.zeros_like(std)
        # assign zero noise to fixed elements
        scale = self._apply_keep_fixed_mask(std)

        return self.gaussian_distribution(loc=loc, scale=scale, mask=mask).sample()

    def _get_location_and_scale_for_conditional(
        self, time_0_features: Tensor, t: Tensor, **kwargs
    ) -> tuple[Tensor, Tensor]:
        # `time_0_features` should have shape `[B, G, 3]`
        # `t` has shape `[B]`

        # FIXME if keep_fixed_mask is not uniform then multiplication of time_0_features by sqrt(1 - sigma**2) breaks zero centering
        # In this case the group_index should reflect the expected noise structure
        sigma = self._apply_keep_fixed_mask(self.schedule.sigma(t))
        # assign zero noise to fixed elements
        sigma = unsqueeze_and_expand_as(sigma, time_0_features)
        mu = torch.sqrt(1 - sigma**2) * time_0_features  # type: ignore

        return mu, sigma

    def sample_conditional(
        self,
        time_0_features: Tensor,
        t: Tensor,
        mask: BoolTensor,
        **kwargs,
    ) -> Tensor:
        r"""Sample from forward process conditional distribution `p(x_t|x_0) = \mathcal{N}(\sqrt{1 - sigma**2} * x_0, sigma)`.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.
        """
        mu, sigma = self._get_location_and_scale_for_conditional(time_0_features, t)

        return self.gaussian_distribution(loc=mu, scale=self.scale * sigma, mask=mask).sample()

    def expected_score_norm(self, t: Tensor, **kwargs) -> Tensor:
        r"""Compute the expected norm of the score at time `t`.

        Per-dimensional expected norm is `1 / sigma(t)`, which can be used
        to normalize neural net outputs for score matching.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of expected score norms.
        """
        exp_score_norm = math.sqrt(3.0) / self.scale / self.schedule.sigma(t)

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
        alpha_t = 1.0 - self.schedule.sigma(t) ** 2
        lambda_t = lambda_0 / (alpha_t + (1.0 - alpha_t) * lambda_0)
        return lambda_t + lambda_0 * psi / 2.0


class ZeroCoMVPDynamics(EuclideanVPDynamics):
    r"""Gaussian diffusion dynamics in the linear subspace `\\sum_m \bm{x_m} = 0` for `x \\in \\mathbb{R}^M`.

    In other words, the center of mass of the system is constrained to be zero. This is used for
    example for logit diffusion to avoid multiplicities (`zero_com_dim=-1`), or when separate CoM
    dynamics are used to represent global chain translations (`zero_com_dim=1`).

    This constraint of `x \\in \\mathbb{R}^M` to `\\sum_m \bm{x_m} = 0` linear subspace removes one
    degree of freedom from the Gaussian distribution, such that:

        `\\mathcal{N}(x|\\mu, \\sigma \\mathbb{I}) = (\\sqrt{2\\pi}\\sigma)^(M-1) \\exp(\frac{1}{2\\sigma^2} ||x - \\mu||^2)`.

    Parameters
    ----------
    schedule
        Noise schedule for the diffusion dynamics.
    zero_com_dim
        Integer tensor dimension over which the zero center of mass linear subspace is enforced.
        Defaults to -1.
    use_prealignment
        Dummy parameter, not used. Keep it for now for backward compatibility.
    """

    def __init__(
        self,
        schedule: CompositeNoiseSchedule,
        scale: float = 1.0,
        zero_com_dim: int = -1,
        use_prealignment: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(schedule, scale, *args, **kwargs)
        self.zero_com_dim = zero_com_dim
        self.use_prealignment = use_prealignment

    def gaussian_distribution(self, loc, scale, mask, *args, **kwargs):
        return ZeroCoMNormal(loc, scale, *args, mask=mask, dim=self.zero_com_dim, **kwargs)

    def sample_conditional(
        self,
        time_0_features: Tensor,
        t: Tensor,
        mask: BoolTensor,
        **kwargs,
    ) -> Tensor:
        return super().sample_conditional(time_0_features, t, mask=mask, **kwargs)

    def score(
        self,
        time_0_features: Tensor,
        time_t_features: Tensor,
        t: Tensor,
        mask: BoolTensor,
        **kwargs,
    ) -> Tensor:
        """Compute the score at time `t`.

        It is expected that the input features are properly projected to the center of mass subspace.
        During training, outputs of score neural nets are zeroed out for fixed elements.
        """
        # note that CoM projection is applied to the score after
        # keep_fixed masking is applied, if provided
        score = super().score(time_0_features, time_t_features, t, **kwargs)
        return project_to_zero_com(score, dim=self.zero_com_dim, mask=mask)


class GroupedZeroCoMVPDynamics(EuclideanVPDynamics):
    r"""Gaussian diffusion dynamics in the linear subspace `\\sum_m \bm{x_m} = 0` for `x \\in \\mathbb{R}^M`.

    The center of mass here is computed in groups, where the assignment of input elements to
    groups is given by a `group_index` tensor which must be provided to the `sample_noise`, `score`,
    and `sample_conditional` methods of this class.

    TODO: Refactor API for group_index.

    Parameters
    ----------
    schedule
        Noise schedule for the diffusion dynamics.
    dim
        Dimension along which to compute the center of mass.
    use_prealignment
        Dummy legacy parameter, not used. Keep it for now for backward compatibility.
    """

    def __init__(
        self,
        schedule: CompositeNoiseSchedule,
        scale: float = 1.0,
        dim: int = 1,
        use_prealignment: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(schedule, scale, *args, **kwargs)
        self.dim = dim
        self.use_prealignment = use_prealignment

    def sample_noise(self, std: Tensor, group_index: MaskedTensor, mask: BoolTensor, **kwargs) -> Tensor:
        """Sample noise.

        Parameters
        ----------
        std
            Standard deviation of the noise, of shape `[B, L]` (or, more generally, of shape `[*S]`).
        """
        # assign zero noise to fixed elements
        std = self._apply_keep_fixed_mask(std)
        std = unsqueeze_and_expand(std, std.shape + (3,))

        loc = torch.zeros_like(std)
        return self.gaussian_distribution(loc, std, mask=mask, group_index=group_index).sample()

    def sample_conditional(
        self, time_0_features: Tensor, t: Tensor, group_index: Tensor, mask: BoolTensor, **kwargs
    ) -> Tensor:
        """Sample from the conditional distribution at time `t`.

        Parameters
        ----------
        time_0_features
            Tensor of shape `[B, L, 3]` (or, more generally, of shape `[*S, M]`).
        t
            Tensor of shape `[B]` (or, more generally, of shape `[S[0]]`).
        """
        mu, sigma = self._get_location_and_scale_for_conditional(time_0_features, t)

        return self.gaussian_distribution(mu, self.scale * sigma, mask=mask, group_index=group_index).sample()

    def gaussian_distribution(self, loc, scale, group_index, mask, *args, **kwargs):
        return GroupedZeroCoMNormal(loc, scale, *args, mask=mask, group_index=group_index, dim=self.dim, **kwargs)

    def score(
        self,
        time_0_features: Tensor,
        time_t_features: Tensor,
        t: Tensor,
        group_index: MaskedTensor,
        mask: BoolTensor,
        **kwargs,
    ) -> Tensor:
        """Compute the score at time `t`.

        It is expected that the input features are properly projected to the center of mass subspace.
        During training, outputs of score neural nets are zeroed out for fixed elements.
        """
        # note that CoM projection is applied to the score after
        # keep_fixed masking is applied, if provided.
        score = super().score(time_0_features, time_t_features, t, **kwargs)
        return grouped_zero_com_projection(score, group_index, bb_mask=mask, dim=self.dim)

    def log_prob(
        self,
        time_0_features: Tensor,
        time_t_features: Tensor,
        t: Tensor,
        mask: BoolTensor,
        **kwargs,
    ) -> Tensor:
        r"""Compute log probability `log p(x_t|x_0)` at time step `t`.

        It is expected that the input features are properly projected to the center of mass subspace.
        Note there is no normalization constant in the log probability.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B]` probs.
        """
        sigma = self.schedule.sigma(t)[..., None]
        scaled_x_minus_mu = (time_t_features - torch.sqrt(1 - sigma**2) * time_0_features) / (
            self.scale * sigma
        )  # [B, M, 3]
        masked_scaled_x_minus_mu = scaled_x_minus_mu * mask[..., None]
        return -0.5 * torch.einsum("bil,bjl->b", masked_scaled_x_minus_mu, masked_scaled_x_minus_mu)
