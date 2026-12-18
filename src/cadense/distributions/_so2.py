import functools
import math
from numbers import Real

import mpmath
import torch
from torch.distributions import Distribution, Normal, constraints

from cadense.geometry import center_angle
from cadense.math import ChebyshevSeries

from ._so2_expected_score_norm_chebyshev_coefficients import _SO2_EXPECTED_SCORE_NORM_CHEBYSHEV_COEFFICIENTS

SUMMATION_CUTOFF_SMALL_SIGMA = 4
SUMMATION_CUTOFF_LARGE_SIGMA = 3
VERY_SMALL_SIGMA_CUTOFF = 0.0
LARGE_SIGMA_CUTOFF = 2.31


def mp_wrapped_normal_pdf(omega, sigma):
    # The large sigma mpmath implementation breaks down in the small sigma regime.
    if sigma > 1.0:
        return _mp_wrapped_normal_large_sigma(omega, sigma)
    return _mp_wrapped_normal_small_sigma(omega, sigma)


def mp_log_wrapped_normal_pdf(omega, sigma):
    pdf = mp_wrapped_normal_pdf(omega, sigma)
    return mpmath.log(pdf)


def mp_wrapped_normal_score(omega, sigma):
    if sigma > 1.0:
        return _mp_wrapped_normal_score_large_sigma(omega, sigma)
    return _mp_wrapped_normal_score_small_sigma(omega, sigma)


def _mp_wrapped_normal_large_sigma(omega, sigma):
    z = omega / 2
    i_pi_tau = -(sigma**2) / 2
    q = mpmath.exp(i_pi_tau)
    return mpmath.jtheta(3, z, q) / (2 * mpmath.pi)


def _mp_wrapped_normal_small_sigma(omega, sigma, normalized=True):
    def summand(l):
        return mpmath.exp(-((omega - 2 * mpmath.pi * l) ** 2) / (2 * sigma**2))

    pdf = mpmath.nsum(summand, [-mpmath.inf, mpmath.inf])
    if normalized:
        pdf = pdf / sigma / mpmath.sqrt(2 * mpmath.pi)
    return pdf


def _mp_wrapped_normal_derivative_small_sigma(omega, sigma, normalized=True):
    def summand(l):
        return -(omega - 2 * mpmath.pi * l) * mpmath.exp(-((omega - 2 * mpmath.pi * l) ** 2) / (2 * sigma**2))

    dpdfdtheta = mpmath.nsum(summand, [-mpmath.inf, mpmath.inf]) / sigma**2
    if normalized:
        dpdfdtheta = dpdfdtheta / mpmath.sqrt(2 * mpmath.pi) / sigma
    return dpdfdtheta


def _mp_wrapped_normal_score_small_sigma(omega, sigma):
    return _mp_wrapped_normal_derivative_small_sigma(omega, sigma, normalized=False) / _mp_wrapped_normal_small_sigma(
        omega, sigma, normalized=False
    )


def _mp_wrapped_normal_score_large_sigma(omega, sigma):
    z = omega / 2
    q = mpmath.exp(-(sigma**2) / 2)
    pdf = mpmath.jtheta(3, z, q)
    dpdfdz = mpmath.jtheta(3, z, q, derivative=1)
    return 0.5 * dpdfdz / pdf


def _expected_score_mp(sigma):
    return mpmath.sqrt(
        mpmath.quad(
            lambda x: mp_wrapped_normal_score(x, sigma) ** 2 * mp_wrapped_normal_pdf(x, sigma),
            [0, 2 * mpmath.pi],
        )
    )


def expected_score_norm(sigma):
    f_interp = ChebyshevSeries(
        torch.tensor(_SO2_EXPECTED_SCORE_NORM_CHEBYSHEV_COEFFICIENTS, device=sigma.device, dtype=torch.float64),
        a=[0.0],
        b=[1.0],
    )
    # NOTE interpolant has sigma^(-1) power removed
    return sigma.pow(-1) * f_interp(torch.exp(-sigma))


@functools.cache
def _expected_score_chebyshev_series():
    def f(exp_sigma):
        def inner(exp_sigma):
            sigma = -math.log(exp_sigma)
            # Remove 1/sigma**1 singularity
            return sigma * _expected_score_mp(sigma)

        return exp_sigma.clone().apply_(inner)

    with mpmath.workdps(100):
        f_interp = ChebyshevSeries.fit(f, d=1, order=100, a=[0.0], b=[1.0])

    return f_interp


def wrapped_normal_pdf(omega, sigma):
    return torch.where(
        sigma > LARGE_SIGMA_CUTOFF,
        _wrapped_normal_large_sigma(omega, sigma),
        _wrapped_normal_small_sigma(omega, sigma),
    )


def wrapped_normal_logprob(omega, sigma):
    return torch.where(
        sigma > LARGE_SIGMA_CUTOFF,
        _log_wrapped_normal_large_sigma(omega, sigma),
        _log_wrapped_normal_small_sigma(omega, sigma),
    )


def wrapped_normal_score(omega, sigma):
    omega = omega.requires_grad_()
    omega, sigma = torch.broadcast_tensors(omega, sigma)
    score = torch.vmap(torch.vmap(torch.func.grad(wrapped_normal_logprob)))(omega, sigma)
    return score.detach()


def _wrapped_normal_small_sigma(omega, sigma):
    wrapped_omega = (
        torch.arange(
            -SUMMATION_CUTOFF_SMALL_SIGMA, SUMMATION_CUTOFF_SMALL_SIGMA + 1, dtype=omega.dtype, device=omega.device
        )
        * 2
        * math.pi
        + omega[..., None]
    )
    wrapped_prob = torch.exp(-(wrapped_omega**2) / (2 * sigma[..., None] ** 2))
    wrapped_prob = wrapped_prob / math.sqrt(2 * math.pi) / sigma[..., None]
    return wrapped_prob.sum(-1)


def _wrapped_normal_large_sigma(omega, sigma):
    p = torch.arange(1, SUMMATION_CUTOFF_LARGE_SIGMA, dtype=omega.dtype)
    summands = torch.exp(-(p**2) * sigma[..., None] ** 2 / 2) * torch.cos(p * omega[..., None])
    density = (1 + 2 * summands.sum(-1)) / (2 * math.pi)
    return density


def _log_wrapped_normal_small_sigma(omega, sigma):
    log_scale = math.log(sigma) if isinstance(sigma, Real) else sigma.log()
    wrapped_omega = (
        torch.arange(
            -SUMMATION_CUTOFF_SMALL_SIGMA, SUMMATION_CUTOFF_SMALL_SIGMA + 1, dtype=omega.dtype, device=omega.device
        )
        * 2
        * math.pi
        + omega[..., None]
    )
    summands = -(wrapped_omega**2) / (2 * sigma[..., None] ** 2)
    return torch.logsumexp(summands, dim=-1) - math.log(math.sqrt(2 * math.pi)) - log_scale


def _log_wrapped_normal_large_sigma(omega, sigma):
    p = torch.arange(1, SUMMATION_CUTOFF_LARGE_SIGMA, dtype=omega.dtype, device=omega.device)
    summands = torch.exp(-(p**2) * sigma[..., None] ** 2 / 2) * torch.cos(p * omega[..., None])
    return torch.log1p(2 * summands.sum(-1)) - math.log(2 * math.pi)


class WrappedNormal(Distribution):
    r"""Wrapped Gaussian distribution.

     .. math::
        \phi(\omega| \mu, \sigma^2) = \frac{1}{\sqrt{2 \pi} \sigma }\sum_{l=-\infty}{+\infty}  \exp(-(\omega - \mu - 2\pi l ) \sigma^2 / 2)

    Parameters
    ----------
        loc (torch.Tensor): mean angle `\mu` of shape [N, 1] where N is shape of scale.
        scale (torch.Tensor): Scale `\sigma` of the distribution of shape [N] where the scale corresponds to
            the standard deviation of the normals which are wrapped.
    """

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.real
    has_rsample = False

    def __init__(
        self,
        loc: torch.Tensor,
        scale: torch.Tensor,
        validate_args=None,
    ):
        super().__init__(validate_args=validate_args)
        self.loc = loc
        self.scale = scale

    def log_prob(self, angle):
        return wrapped_normal_logprob(center_angle(angle - self.loc), self.scale)

    def sample(self, sample_shape=torch.Size()):
        unwrapped_sample = self.loc + self.scale * Normal(0, 1).sample(sample_shape)
        return center_angle(unwrapped_sample)

    def score(self, angle):
        centered = center_angle(angle - self.loc)
        centered, scale = torch.broadcast_tensors(centered, self.scale)
        centered_shape = centered.shape
        centered = centered.reshape(-1, centered_shape[-1])
        scale = scale.reshape(-1, centered_shape[-1])

        score = wrapped_normal_score(centered.double(), scale.double())
        return score.reshape(angle.shape).to(angle.dtype)

    def expected_score_norm(self):
        return expected_score_norm(self.scale)
