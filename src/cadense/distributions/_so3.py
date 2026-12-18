import functools
import math

import mpmath
import torch
import torch.nn.functional as F
from torch.distributions import Distribution, constraints

from cadense.geometry import axis_angle_to_matrix, matrix_to_axis_angle, split_axis_angle
from cadense.math import ChebyshevSeries, find_root_chandrupatla
from cadense.math._faddeeva import _voigt_l_impl, _voigt_v_impl

from ._igso3_expected_score_norm_chebyshev_coefficients import _IGSO3_EXPECTED_SCORE_NORM_CHEBYSHEV_COEFFICIENTS


def _igSO3_prob_mp(omega, t):
    # Matthies et. al 1988 equation A2
    z = omega / 2
    q = mpmath.exp(-t / 2)
    v = mpmath.jtheta(2, z, q, derivative=1)
    return (-mpmath.power(q, -0.25) / (2 * mpmath.sin(z))) * v


def _igSO3_score_norm_mp(omega, t):
    z = omega / 2
    q = mpmath.exp(-t / 2)
    v = mpmath.jtheta(2, z, q, derivative=1)
    vp = mpmath.jtheta(2, z, q, derivative=2)
    return vp / (2 * v) - 1 / (2 * mpmath.tan(z))


def _igSO3_expected_score_norm_mp(t):
    return mpmath.sqrt(
        mpmath.quad(
            lambda x: _igSO3_score_norm_mp(x, t) ** 2 * _igSO3_prob_mp(x, t) * (1 - mpmath.cos(x)) / mpmath.pi,
            [0.0, mpmath.pi],
        )
    )


@functools.cache
def _igSO3_expected_score_norm_chebyshev_series():
    def f(q):
        def inner(q):
            t = -2 * math.log(q)
            # remove t^(-1/2) singularity
            return t ** (1 / 2) * _igSO3_expected_score_norm_mp(t)

        return q.clone().apply_(inner)

    with mpmath.workdps(100):
        f_interp = ChebyshevSeries.fit(f, d=1, order=100, a=[0.0], b=[1.0])

    return f_interp


@torch.compile(fullgraph=True)
def igSO3_expected_score_norm(t):
    q = torch.exp(-t / 2)
    # NOTE we use explicitly cached coefficients instead of _igSO3_expected_score_norm_chebyshev_series because initial calculation is slow
    f_interp = ChebyshevSeries(
        torch.tensor(_IGSO3_EXPECTED_SCORE_NORM_CHEBYSHEV_COEFFICIENTS, device=t.device, dtype=t.dtype),
        a=[0.0],
        b=[1.0],
    )
    # NOTE interpolant has t^(-1/2) power removed to fix singularity at t=0
    return t.pow(-1 / 2) * f_interp(q)


def _igSO3_logprob_small_t_small_omega(omega, t):
    eps = t / 2
    sqrt_pi = math.sqrt(math.pi)

    return (
        math.log(sqrt_pi)
        + (eps / 4)
        - (3 / 2) * torch.log(eps)
        + torch.log1p(
            +torch.exp(-(math.pi**2) / eps) * ((4 * (math.pi**2) / eps) - 2)
            + omega.pow(2)
            * (
                (1 - 2 * torch.exp(-(math.pi**2) / eps)) * (eps - 6) * eps.pow(2)
                + torch.exp(-(math.pi**2) / eps) * (4 * (math.pi**2) * (eps - 12) * eps + 16 * math.pi**4)
            )
            / (24 * eps.pow(3))
        )
    )


def _igSO3_logprob_small_t(omega, t):
    # truncated expansion in qbar = exp(-2 pi^2/t)
    # Matthies et. al 1988 equation A12

    # NOTE next term ~ exp(-2 pi (2 pi - omega) / eps) exp(-omega^2 / 4 eps)
    # => max delta ~ exp(-9 pi^2 / (2t)) at omega = pi
    # t = (-9 pi^2)/(2 log delta)
    # delta = 1e-16 => t ~ 1.21

    sqrt_pi = math.sqrt(math.pi)
    eps = t / 2

    return (
        math.log(sqrt_pi / 2)
        + (1 / 4) * (eps - omega.pow(2) / eps)
        - (3 / 2) * torch.log(eps)
        + torch.log(
            omega
            - torch.exp(-torch.pi * (torch.pi - omega) / eps)
            * ((omega - 2 * torch.pi) + (omega + 2 * torch.pi) * torch.exp(-2 * torch.pi * omega / eps))
        )
        - torch.log(torch.sin(omega / 2))
    )


def _igSO3_logprob_large_t_small_omega(omega, t, lmax: int = 10):
    l = torch.arange(1, lmax, dtype=omega.dtype, device=omega.device)
    omega = omega.unsqueeze(-1)
    t = t.unsqueeze(-1)

    return torch.log1p(
        (
            (2 * l + 1)
            * torch.exp(-l * (l + 1) * t / 2)
            * ((2 * l + 1) - (1 / 6) * (l * (2 * l * l + 3 * l + 1)) * omega.pow(2))
        ).sum(dim=-1)
    )


def _igSO3_logprob_large_t(omega, t, lmax: int = 10):
    l = torch.arange(1, lmax, dtype=omega.dtype, device=omega.device)

    omega = omega.unsqueeze(-1)
    t = t.unsqueeze(-1)

    return torch.log1p(
        (
            (1 / torch.sin(omega / 2)) * (2 * l + 1) * torch.exp(-l * (l + 1) * t / 2) * torch.sin(omega * (l + 1 / 2))
        ).sum(dim=-1)
    )


# largest value of t where we will use small_t approximations
_IGSO3_LOGPROB_SMALL_T_CUTOFF = 1.0
_IGSO3_LOGPROB_SMALL_OMEGA_CUTOFF = 1e-5


def igSO3_logprob(omega, t):
    # lth term in large t expansion ~ exp(-l(l + 1) t / 2)
    # lth term ~ exp(-l * (l + 1) * t / 2) ~ 1.3e-24 for l = 10, t = 1.0

    small_t = t < _IGSO3_LOGPROB_SMALL_T_CUTOFF
    small_omega = omega < _IGSO3_LOGPROB_SMALL_OMEGA_CUTOFF

    return torch.where(
        small_t,
        torch.where(small_omega, _igSO3_logprob_small_t_small_omega(omega, t), _igSO3_logprob_small_t(omega, t)),
        torch.where(small_omega, _igSO3_logprob_large_t_small_omega(omega, t), _igSO3_logprob_large_t(omega, t)),
    )


def igSO3_score_norm(omega, t):
    omega, t = torch.broadcast_tensors(omega, t)
    shape = omega.shape

    omega = omega.reshape(-1)
    t = t.reshape(-1)

    small_t = t < _IGSO3_LOGPROB_SMALL_T_CUTOFF
    small_omega = omega < _IGSO3_LOGPROB_SMALL_OMEGA_CUTOFF

    dlogp_small_t = torch.func.vmap(torch.func.grad(_igSO3_logprob_small_t), in_dims=(0, 0))
    dlogp_small_t_small_omega = torch.func.vmap(torch.func.grad(_igSO3_logprob_small_t_small_omega), in_dims=(0, 0))
    dlogp_large_t = torch.func.vmap(torch.func.grad(_igSO3_logprob_large_t), in_dims=(0, 0))
    dlogp_large_t_small_omega = torch.func.vmap(torch.func.grad(_igSO3_logprob_large_t_small_omega), in_dims=(0, 0))

    return torch.where(
        small_t,
        torch.where(small_omega, dlogp_small_t_small_omega(omega, t), dlogp_small_t(omega, t)),
        torch.where(small_omega, dlogp_large_t_small_omega(omega, t), dlogp_large_t(omega, t)),
    ).view(*shape)


def _erf_re_impl(x, y):
    assert (x >= 0).all()
    assert (y >= 0).all()
    return 1 - torch.exp(-x.pow(2) + y.pow(2)) * (
        torch.cos(2 * x * y) * _voigt_v_impl(y, x) - torch.sin(2 * x * y) * _voigt_l_impl(y, x)
    )


def _igSO3_cdf_small_t_order1(omega, t):
    # analytic integral of first term in qbar expansion for pdf

    # NOTE next term ~ exp(-pi (pi - omega) / eps) * exp(-omega^2 / 4 eps)
    # => max delta ~ exp(-pi^2 / 2 t) at omega = pi
    # => t = (-pi^2) / (2 log delta)
    # delta = 1e-16 => t ~ 0.13

    eps = t / 2

    sqrt_pi = math.sqrt(math.pi)

    x = omega / (2 * eps.sqrt())
    y = eps.sqrt() / 2

    return _erf_re_impl(x, y) - 2 * torch.exp((eps - omega.pow(2) / eps) / 4) * torch.sin(omega / 2) / (
        sqrt_pi * eps.sqrt()
    )


def _igSO3_cdf_large_t(omega, t, lmax: int = 30):
    # lth term ~ exp(-l * (l + 1) * t / 2)
    # l = 30 => exp(-l * (l + 1) * 0.1 / 2) ~ 6.387142293058423e-21
    l = torch.arange(1, lmax, dtype=omega.dtype, device=omega.device)

    term0 = omega - torch.sin(omega)

    omega = omega.unsqueeze(-1)
    t = t.unsqueeze(-1)
    rest = (
        (2 * l + 1)
        * torch.exp(-l * (l + 1) * t / 2)
        * (torch.sin(l * omega) / l - torch.sin((l + 1) * omega) / (l + 1))
    ).sum(dim=-1)

    return (term0 + rest) / torch.pi


# largest value of t where we will use small_t approximations
_IGSO3_MARGINAL_CDF_SMALL_T_CUTOFF = 0.1


@torch.compile(fullgraph=True, dynamic=True)
def igSO3_cdf(omega, t):
    return torch.where(
        t < _IGSO3_MARGINAL_CDF_SMALL_T_CUTOFF,
        _igSO3_cdf_small_t_order1(omega, t),
        _igSO3_cdf_large_t(omega, t),
    )


def igSO3_inverse_cdf(p: torch.Tensor, t: torch.Tensor, return_rootfinder_metadata: bool = False):
    target_dtype = torch.promote_types(p.dtype, t.dtype)

    # NOTE we do calculation in float64 and then cast
    # TODO check numerics are ok for float32
    p = p.to(torch.float64)
    t = t.to(torch.float64)

    eps = 1e-12
    p = p.clamp(min=eps, max=1 - eps)

    def f(omega):
        return igSO3_cdf(omega, t) - p

    a = torch.zeros_like(p)
    b = torch.pi * torch.ones_like(p)
    omega, meta = find_root_chandrupatla(f, a, b)

    omega = omega.to(target_dtype)
    if return_rootfinder_metadata:
        return omega, meta
    else:
        return omega


@torch.no_grad()
def sample_igSO3_angle(t: torch.Tensor, size, generator=None):
    p = torch.rand(*size, *t.shape, generator=generator, device=t.device, dtype=t.dtype)
    omega, meta = igSO3_inverse_cdf(p, t, return_rootfinder_metadata=True)
    assert meta["converged"].all()
    return omega


class IsotropicGaussianSO3(Distribution):
    r"""Isotropic Gaussian distribution on SO(3).

    We follow the conventions of the FrameDiff paper (https://arxiv.org/abs/2302.02277), see Proposition 3.3
    for details.

    The distribution is given by the following density:
    .. math::
        f(\omega, \sigma^2) = \sum_l (2l + 1) \exp(-l (l+1) \sigma^2 / 2)  \frac{\sin(\omega (l + 1/2))}{\sin(\omega/2)}
    where `\omega = \omega(g_0^T g)` is the angle, `g_0` is the mean group element, and `sigma^2` is the scale.

    Parameters
    ----------
        loc (torch.Tensor): Mean group element `g_0` of shape [N, 3, 3] where N is shape of scale.
        scale (torch.Tensor): Scale `\sigma^2` of the distribution of shape [N].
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
        self.loc = loc if loc.ndim > 2 else loc[None]
        self.scale = scale
        assert self.loc.shape[:-2] == self.scale.shape, "loc and scale must have the same batch dimensions."
        assert self.loc.shape[-1] == 3 and self.loc.shape[-2] == 3, "loc must have the last two dimensions of size 3."
        assert torch.all(self.scale > 0.0), "scale must be greater than 0.0"

    @torch.no_grad()
    def sample(self, sample_shape=torch.Size()) -> torch.Tensor:
        """Sample from the distribution using cdf sampling.

        Parameters
        ----------
            sample_shape (torch.Size, optional): Shape of the samples. Defaults to torch.Size().

        Returns
        -------
            torch.Tensor: Sampled group elements of shape [*sample_shape, *self.scale.shape, 3, 3].
        """
        axis = F.normalize(torch.randn((*sample_shape, *self.scale.shape, 3), device=self.loc.device), dim=-1)
        angle = sample_igSO3_angle(self.scale, sample_shape)[..., None]

        angleaxis = angle * axis
        group_element = axis_angle_to_matrix(angleaxis)
        # Order of multiplication is not important here, see Appendix B of Leach et al.
        # We adopt same right-multiplication convention as in FrameDiff codebase.
        group_element = torch.einsum("...ij,...jk->...ik", self.loc, group_element)
        return group_element

    def log_prob(self, groupelem: torch.Tensor, include_measure: bool = False) -> torch.Tensor:
        """Compute the log probability of the input SO(3) group element.

        Parameters
        ----------
            groupelem (torch.Tensor): SO(3) group element of shape [*self.scale, 3, 3].
            include_measure (bool, optional): If True, compute the include_measure log probability over angles. Defaults to False.
        """
        self._validate_shape(groupelem)
        angleaxis = matrix_to_axis_angle(self.loc.transpose(-1, -2) @ groupelem)
        angle = torch.linalg.norm(angleaxis, dim=-1)

        log_prob = igSO3_logprob(angle, self.scale)

        if include_measure:
            log_prob = log_prob + torch.log(1 - torch.cos(angle)) - math.log(math.pi)

        return log_prob

    def prob(self, groupelem: torch.Tensor, include_measure: bool = False) -> torch.Tensor:
        """Compute the density of the input SO(3) group element.

        Parameters
        ----------
            groupelem (torch.Tensor): SO(3) group element of shape [*self.scale, 3, 3].
            include_measure (bool, optional): If True, include factor of `(1 - cos(w))/pi` from Haar measure on SO3. Defaults to False.
        """
        return self.log_prob(groupelem, include_measure=include_measure).exp()

    def score(self, groupelem: torch.Tensor, eps=1e-6) -> torch.Tensor:
        """Compute the Stein score in the input angle-axis representation of the Lie Algebra.

        Note: The score is an element of the Lie Algebra and not of the tangent space of the
        corresponding Lie group element.

        Parameters
        ----------
            groupelem (torch.Tensor): SO(3) group element [*self.scale.shape, 3, 3].

        Returns
        -------
            torch.Tensor: Score at `groupelem` in the axis-angle representation of the Lie Alebra.
        """
        # TODO: Currently batching is not supported as it is not need for diffusion (bs is equal to number of scales). Add this later.
        self._validate_shape(groupelem)
        angleaxis = matrix_to_axis_angle(groupelem @ self.loc.transpose(-1, -2))
        angle, axis = split_axis_angle(angleaxis)

        score_norm = igSO3_score_norm(angle, self.scale)[..., None]

        # Note that `axis` corresponds to ``\log(r^{(0,t)})/\omega^{(t)}`` in Proposition 3.4 of FrameDiff.
        # To see why note that the `log` operation maps a group element to the coreresponding Lie algebra element.
        # Furthermore, any skew-symmetric matrix ``A`` in the Lie algebra can be written as
        # ``A = \omega \sum_{i=1}^3 \hat{v}_i T_i``
        # where ``\hat{v}`` is the normalized axis and ``T_i`` are the basis matrices of the Lie algebra.
        return score_norm * axis

    def expected_score_norm(self) -> torch.Tensor:
        """Compute the expected norm of the score function.

        Returns
        -------
            torch.Tensor: Expected norm of the score function.
        """
        return igSO3_expected_score_norm(self.scale)

    def _validate_shape(self, groupelem: torch.Tensor):
        if groupelem.shape[-1] != 3 and groupelem.shape[-2] != 3:
            raise ValueError("Input tensor must have the last two dimensions of size 3.")
