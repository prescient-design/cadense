import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import ModuleList

_EPSILON = 1e-3


class NoiseSchedule(torch.nn.Module):
    r"""Base class for noise schedules.

    For an SDE

        dx = f(x, t) dt + g_t dW

    with conditional distribution at time `t` given by

        p(x_t | x_0) = N(x_t ; \alpha_t x_0, \sigma_t^2 I) ,

    we expose some or all of the following parameters:

        - `g_t`: The diffusion coefficient.
        - `\alpha_t`: The scale factor for the mean of the conditional at time `t`.
        - `\sigma_t`: The standard deviation of the conditional at time `t`.

    In the variance-preserving case where the SDE can be written

        dx = -0.5 \beta_t x dt + \sqrt{\beta_t} dW ,

    we also expose `\beta_t`.
    """

    def sigma(self, t: Tensor) -> Tensor:
        """Get standard deviation of noise at time `t`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `B` standard deviations. Tensor of shape `[B,]`.
        """
        raise NotImplementedError("`sigma` is not implemented for the chosen NoiseSchedule.")

    def beta(self, t: Tensor) -> Tensor:
        """Get beta parameter at time `t`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `B` beta parameters. Tensor of shape `[B,]`.
        """
        raise NotImplementedError("`beta` is not implemented for the chosen NoiseSchedule.")

    def alpha(self, t: Tensor) -> Tensor:
        """Get scale factor for the mean of the conditional at time `t`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Tensor of shape `[B,]`.
        """
        raise NotImplementedError("`alpha` is not implemented for the chosen NoiseSchedule.")

    def g(self, t: Tensor) -> Tensor:
        """Get diffusion coefficient at time `t`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Tensor of shape `[B,]`.
        """
        raise NotImplementedError("`g` is not implemented for the chosen NoiseSchedule.")


class LinearBetaNoiseSchedule(NoiseSchedule):
    r"""Noise schedule linear in \beta(t): `\beta(t) = \beta_{min} + t * (\beta_{max} - \beta_{min})`.

    Based on Appendix I.3 of framediff paper: https://arxiv.org/abs/2302.02277
    Used for Euclidean dynamics.

    Parameters
    ----------
        min_beta
            `\\beta_{min}`. Defaults to 0.0. Framediff used 0.1 but that prevents faithful reconstruction using GroundTruthSampler, due to last step gap.
        max_beta
            `\\beta_{max}`. Defaults to 20.0, as in framediff.

    Notes
    -----
    This essentially exactly follows foldiff, but it has horrendous numerics.
    We might want to base ourselves on https://arxiv.org/pdf/2107.00630.pdf instead
    and potentially explicitly define a discretization grid when using Euler integration
    as this allows us to ensure that every dt is > epsilon for numerical stability
    and to compute a more accurate dsigma_dt.
    """

    def __init__(self, min_beta: float = 0.01, max_beta: float = 20.0):
        super().__init__()
        self.min_beta = min_beta
        self.max_beta = max_beta

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

        `\sigma(t) = \sqrt{1 - np.exp(-\bar{\beta_t})}` where the cumulative `\bar{\beta_t} = t \beta_{min} + 0.5 t^2 (\beta_{max} - \beta_{min})`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Standard deviation of noise at time `t`. Tensor of shape `[B,]`.
        """
        cumulative_b_t = t * self.min_beta + 0.5 * t**2 * (self.max_beta - self.min_beta)
        return torch.sqrt(1 - torch.exp(-cumulative_b_t))

    def beta(self, t: Tensor) -> Tensor:
        r"""Beta parameter at time `t`.

        `\beta(t) = \beta_{min} + t * (\beta_{max} - \beta_{min})`

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Beta parameter at time `t`. Tensor of shape `[B,]`.
        """
        return self.min_beta + t * (self.max_beta - self.min_beta)


class PolynomialNoiseSchedule(NoiseSchedule):
    r"""A variance preserving noise schedule based on a simple polynomial equation.

    `alpha(t) = 1 - t^power` and `sigma(t) = sqrt(1 - alpha(t)^2)`
    As used in https://arxiv.org/pdf/2203.17003.pdf.

    See B.2 in Chroma appendix https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06728-8/MediaObjects/41586_2023_6728_MOESM1_ESM.pdf
    for a more detailed relation between alpha and other VP SDE parameters.

    Parameters
    ----------
    min_sigma
        Minimum standard deviation of noise. Defaults to 0.0.
    max_sigma
        Maximum standard deviation of noise. Defaults to 1.0.
    power
        Power of the polynomial. Defaults to 2.0. Note that 3.0 can be a strong alternative.
    """

    def __init__(self, min_sigma: float = 0.0, max_sigma: float = 1.0, power: float = 2.0, epsilon: float = _EPSILON):
        super().__init__()
        self.min_alpha = math.sqrt(1 - max_sigma**2)
        self.max_alpha = math.sqrt(1 - min_sigma**2)
        self.power = power
        self._epsilon = epsilon

    def alpha(self, t: Tensor) -> Tensor:
        r"""Alpha parameter at time `t`, where `\alpha = \sqrt{1 - \sigma^2}.

        `\alpha(t) = 1 - t^power`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Alpha parameter at time `t`. Tensor of shape `[B,]`.
        """
        return (1 - t**self.power) * (self.max_alpha - self.min_alpha) + self.min_alpha

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

        `\sigma(t) = \sqrt{1 - \alpha(t)^2}` where ``.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Standard deviation of noise at time `t`. Tensor of shape `[B,]`.
        """
        alpha = self.alpha(t)
        return torch.sqrt(1 - alpha**2)

    def beta(self, t: Tensor) -> Tensor:
        r"""Beta parameter at time `t`.

        `\beta(t) = -2 * \frac{d\log \alpha(t)}{dt}` to match the `\beta` parameter in framediff SDE.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Beta parameter at time `t`. Tensor of shape `[B,]`.
        """
        t[t == 1.0] = t[t == 1.0] - self._epsilon
        alpha = self.alpha(t)
        d_log_alpha_dt = -self.power * t ** (self.power - 1) * (self.max_alpha - self.min_alpha) / (alpha)
        return -2 * d_log_alpha_dt


class LogLinearSNRNoiseSchedule(NoiseSchedule):
    r"""A variance preserving noise schedule based on log-linear SNR progression.

    `\gamma(t) = \gamma_{min} + t * (\gamma_{max} - \gamma_{min})` and `sigma(t) = \sqrt{sigmoid(\gamma(t))}`.
    Note that `SNR(t) = \exp(-\gamma(t))` and `\gamma(t) = - \log(1 - \sigma(t)^2) + - \log(\sigma(t)^2).
    As presented in https://arxiv.org/pdf/2107.00630.pdf (non-learnable version).

    Parameters
    ----------
    min_sigma
        Minimum standard deviation of noise. Defaults to 0.0.
    max_sigma
        Maximum standard deviation of noise. Defaults to 1.0.
    """

    def __init__(self, min_sigma: float = 0.0, max_sigma: float = 1.0):
        super().__init__()
        self.min_gamma = -math.log(1 - min_sigma**2 + 1e-8) + math.log(min_sigma**2 + 1e-8)
        self.max_gamma = -math.log(1 - max_sigma**2 + 1e-8) + math.log(max_sigma**2 + 1e-8)

    def _gamma(self, t: Tensor) -> Tensor:
        r"""Gamma parameter at time `t`.

        `\gamma(t) = \gamma_{min} + t * (\gamma_{max} - \gamma_{min})`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Gamma parameter at time `t`. Tensor of shape `[B,]`.
        """
        return t * (self.max_gamma - self.min_gamma) + self.min_gamma

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

        `\sigma(t) =  \sqrt{sigmoid(\gamma(t))}` where `\gamma(t) = \gamma_{min} + t * (\gamma_{max} - \gamma_{min})`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Standard deviation of noise at time `t`. Tensor of shape `[B,]`.
        """
        gamma = self._gamma(t)
        return torch.sqrt(torch.nn.functional.sigmoid(gamma))

    def beta(self, t: Tensor) -> Tensor:
        r"""Beta parameter at time `t`.

        `\beta(t) = -2 * \frac{d\log \alpha(t)}{dt}` to match the `\beta` parameter in framediff SDE.
        Here `\alpha(t) = \sqrt{sigmoid(-\gamma(t))}`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Beta parameter at time `t`. Tensor of shape `[B,]`.
        """
        gamma = self._gamma(t)
        d_log_alpha_dt = -0.5 * (self.max_gamma - self.min_gamma) * torch.nn.functional.sigmoid(gamma)
        return -2 * d_log_alpha_dt


class CosineNoiseSchedule(NoiseSchedule):
    r"""A variance preserving noise schedule based on a Cosine function.

    `alpha(t) = \cos(\frac{t + s}{1 + s} * \frac{\pi}{2})^2` and `sigma(t) = sqrt(1 - alpha(t)^2)`
    `s` is an offset that prevents `\beta_t` from being too small at the beginning of the schedule.
    As used in https://arxiv.org/pdf/2102.09672.pdf.

    Parameters
    ----------
    min_sigma
        Minimum standard deviation of noise. Defaults to 0.0.
    max_sigma
        Maximum standard deviation of noise. Defaults to 1.0.
    """

    def __init__(
        self, min_sigma: float = 0.0, max_sigma: float = 1.0, offset: float = 0.0001, epsilon: float = _EPSILON
    ):
        super().__init__()
        self.min_alpha = math.sqrt(1 - max_sigma**2)
        self.max_alpha = math.sqrt(1 - min_sigma**2)
        self.offset = offset
        self._epsilon = epsilon

    def alpha(self, t: Tensor) -> Tensor:
        r"""Alpha parameter at time `t`, where `\alpha = \sqrt{1 - \sigma^2}.

        `\alpha(t) = \cos(\frac{t + s}{1 + s} * \frac{\pi}{2})^2`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Alpha parameter at time `t`. Tensor of shape `[B,]`.
        """
        alpha = torch.cos(((t + self.offset) / (1 + self.offset)) * (math.pi / 2.0)) ** 2
        alpha_0 = torch.cos(((torch.zeros_like(t) + self.offset) / (1 + self.offset)) * (math.pi / 2.0)) ** 2
        alpha = alpha / alpha_0
        alpha = alpha * (self.max_alpha - self.min_alpha) + self.min_alpha
        return alpha

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

        `\sigma(t) = cos(\frac{t + s}{1 + s} * \frac{\pi}{2})^2`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Standard deviation of noise at time `t`. Tensor of shape `[B,]`.
        """
        alpha = self.alpha(t)
        return torch.sqrt(1 - alpha**2)

    def beta(self, t: Tensor) -> Tensor:
        r"""Beta parameter at time `t`.

        `\beta(t) = -2 * \frac{d\log alpha_t}{dt}` to match the `\beta` parameter in framediff SDE.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            Beta parameter at time `t`. Tensor of shape `[B,]`.
        """
        # When t=1, tan(pi/2) and thus d_log_alpha_dt are infinite, we want to avoid this.
        t[t == 1.0] = t[t == 1.0] - self._epsilon
        f = ((t + self.offset) / (1 + self.offset)) * (math.pi / 2.0)
        d_log_alpha_dt = -math.pi * torch.tan(f) / (1 + self.offset)
        return -2 * d_log_alpha_dt


class VPGeometricNoiseSchedule(NoiseSchedule):
    r"""A variance preserving noise schedule based on a geometric progression.

    Parameters
    ----------
    min_sigma
        Effective minimum standard deviation of noise. Defaults to 0.01
    max_sigma
        Effective maximum standard deviation of noise. Defaults to 10.0
    scale
        Scaling factor that typically matches that of the VP SDE. When the
        two scale factors are the same, the min and max noise variance applied
        in the VP correspond to he min_sigma and max_sigma provided here.
        Defaults to 1.0
    """

    def __init__(self, min_sigma: float = 0.01, max_sigma: float = 10.0, scale: float = 1.0):
        super().__init__()
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.scale = scale
        self._scale_square = scale**2
        self._log_max_min_ratio = math.log(max_sigma / min_sigma)

    def _u(self, t: Tensor) -> Tensor:
        r"""Parameter that controls the geometric progression of the noise.

        This is the effective noise scale at time `t`.
        """
        return self.min_sigma ** (1 - t) * self.max_sigma**t

    def _dudt(self, t: Tensor) -> Tensor:
        r"""Compute derivative of the effective noise scale at time `t`."""
        return self._u(t) * self._log_max_min_ratio

    def alpha(self, t: Tensor) -> Tensor:
        r"""Alpha parameter at time `t`, where `\alpha = \sqrt{1 - \sigma^2}.

        For small `u(t)`, `\alpha(t) \approx 1 - u(t)^2`, or `\sigma(t) \approx u(t)`.
        For large `u(t)`, `\alpha(t) \approx 0`, or `\sigma(t) \approx 1`.
        """
        return self._scale_square / (self._scale_square + self._u(t).square())

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`."""
        return torch.sqrt(1 - self.alpha(t))

    def beta(self, t: Tensor) -> Tensor:
        r"""Beta parameter at time `t`."""
        return 2 * self.alpha(t) * self._u(t) * self._dudt(t) / self._scale_square


# -------------------------- Variance exploding noise schedules used for SO(2) and SO(3) --------------------------


class VEGeometricNoiseSchedule(NoiseSchedule):
    r"""Noise schedule that exponentially increases the variance of the noise over time.

    Based on Song et al. (https://arxiv.org/abs/2011.13456).

    Parameters
    ----------
        min_sigma (torch.Tensor): ``\sigma_{min}`` of noise. Defaults to 0.1, as in framediff, see Appendix I.4.
        max_sigma (torch.Tensor): ``\sigma_{max}`` of noise. Defaults to 1.5, as in framediff, see Appendix I.4.
    """

    def __init__(self, min_sigma: Tensor = 0.1, max_sigma: Tensor = 1.5):
        super().__init__()
        self.low = min_sigma
        self.high = max_sigma
        self._g_coeff = math.sqrt(2 * math.log(self.high / self.low))

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

                ``\sigma(t) = \sigma_{min}^{1-t} * \sigma_{max}^t``

        Parameters
        ----------
            t (torch.Tensor): Time points at which to evaluate the noise schedule.

        Returns
        -------
            torch.Tensor: Standard deviation of noise at time `t`.
        """
        return self.low ** (1 - t) * self.high**t

    def g(self, t: Tensor) -> Tensor:
        r"""Diffusion coefficent ``g(t) = \sqrt{d/dt \sigma(t)^2}`` as in framediff (Appendix I.3).

        Parameters
        ----------
            t (torch.Tensor): Time points at which to evaluate the noise schedule.

        Returns
        -------
            torch.Tensor: Diffusion coefficient at time `t`.
        """
        return self.sigma(t) * self._g_coeff


class LogarithmicSchedule(NoiseSchedule):
    r"""Logarithmic noise schedule as used by FrameDiff, see Appendix I.3.

    Parameters
    ----------
        min_sigma (torch.Tensor): ``\sigma_{min}`` of noise. Defaults to 0.1, as in framediff, see Appendix I.4.
        max_sigma (torch.Tensor): ``\sigma_{max}`` of noise. Defaults to 1.5, as in framediff, see Appendix I.4.
    """

    def __init__(self, min_sigma: Tensor = 0.1, max_sigma: Tensor = 1.5):
        super().__init__()
        self.register_buffer("low", torch.tensor(min_sigma)[None])
        self.register_buffer("high", torch.tensor(max_sigma)[None])

    def sigma(self, t: Tensor) -> Tensor:
        r"""Scale of noise at time `t`.

                ``\sigma(t) = \log(t * \exp(\sigma_{max}) + (1 - t) * \exp(\sigma_{min}))``

        Parameters
        ----------
            t (torch.Tensor): Time points at which to evaluate the noise schedule.

        Returns
        -------
            torch.Tensor: Standard deviation of noise at time `t`.
        """
        return torch.log(t * torch.exp(self.high) + (1 - t) * torch.exp(self.low))

    def g(self, t: Tensor) -> Tensor:
        r"""Diffusion coefficent ``g(t) = \sqrt{d/dt \sigma(t)^2}`` as in framediff (Appendix I.3).

        Parameters
        ----------
            t (torch.Tensor): Time points at which to evaluate the noise schedule.

        Returns
        -------
            torch.Tensor: Diffusion coefficient at time `t`.
        """
        return torch.sqrt(2 * (torch.exp(self.high) - torch.exp(self.low)) * self.sigma(t) / torch.exp(self.sigma(t)))


# -------------------------- Composite noise schedule --------------------------
class CompositeNoiseSchedule(NoiseSchedule):
    r"""A composite noise schedule that combines multiple noise schedules.

    Arg `t` that represents time is expected to be a 1D tensor of shape `[B,]`.

    Parameters
    ----------
    schedules : List
        List of `S` noise schedules
        TODO: this should become List[NoiseSchedule]
    noise_levels : Optional[torch.masked.MaskedTensor]
        Noise levels for each input. Expected to be a tensor of shape `[B, M]`.
    """

    def __init__(self, schedules: list[NoiseSchedule], noise_levels: Optional[torch.masked.MaskedTensor] = None):
        super().__init__()
        assert len(schedules) > 0, "At least one noise schedule must be provided."
        self.schedules = ModuleList(schedules)
        self.set_noise_levels(noise_levels)

    def _get_unmasked_noise_levels(self):
        # TODO: consider more safe handling
        # Without detach/clone, the noise_levels tensor is modified in place
        # and can affect grad computation.
        unmasked_noise_levels = self.noise_levels.detach().clone()
        unmasked_noise_levels *= self.noise_levels_mask

        return unmasked_noise_levels

    def _check_noise_level_compatiblity(self):
        """Check that noise levels are compatible with the number of schedules.

        TODO: User is free to supply more noise schedules than noise levels, where the
        excess noise schedules are just ignored. This could lead to silent
        "failure"/unexpected behavior if the user expects every noise schedule
        that they provided to be used.
        """
        max_level = self._get_unmasked_noise_levels().max().item()
        assert max_level <= len(self.schedules) - 1, "Noise levels must be at most the number of schedules - 1."

    def _gather_using_noise_levels(self, input: Tensor) -> Tensor:
        unmasked_noise_levels = self._get_unmasked_noise_levels()
        return input.gather(-1, unmasked_noise_levels.to(input.device))

    def set_noise_levels(self, noise_levels: torch.masked.MaskedTensor | None):
        if noise_levels is not None:
            assert noise_levels.get_data().dtype == torch.int64  # type: ignore

            # NOTE these are not registered as buffers because they are not meant to be part of the module's persistent state
            # since they are updated with every set_modeling_task call
            self.noise_levels = noise_levels.get_data()
            self.noise_levels_mask = noise_levels.get_mask()
            self._check_noise_level_compatiblity()
        else:
            self.noise_levels = None
            self.noise_levels_mask = None

    def _gather_child_values(self, method_name: str, t: Tensor) -> Tensor:
        assert len(t.size()) == 1, "Time must be a 1D tensor."

        try:
            values_list = [getattr(schedule, method_name)(t) for schedule in self.schedules]
        except NotImplementedError as e:
            raise NotImplementedError(
                f"`{method_name}` is not implemented on one of the `NoiseSchedules` comprising this `CompositeNoiseSchedule`."
            ) from e

        values = torch.stack(values_list, dim=-1)  # [B, S]
        return self._gather_using_noise_levels(values)  # [B, L]

    def sigma(self, t: Tensor) -> Tensor:
        return self._gather_child_values("sigma", t)

    def beta(self, t: Tensor) -> Tensor:
        return self._gather_child_values("beta", t)

    def g(self, t: Tensor) -> Tensor:
        return self._gather_child_values("g", t)

    def alpha(self, t: Tensor) -> Tensor:
        return self._gather_child_values("alpha", t)
