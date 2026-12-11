import functools
from typing import Optional, Union

import einops
import torch

from ._dct import _dct_ii_fft, _idct_ii_fft


@functools.lru_cache(maxsize=128)
def chebyshev_t_roots(N: int, device=None, dtype=None):
    k = torch.arange(N, device=device, dtype=dtype)
    xk = torch.cos(torch.pi * (2 * k + 1) / (2 * N))
    return xk


@functools.lru_cache(maxsize=128)
def chebyshev_t_barycentric_interpolation_weights(N: int, device=None, dtype=None):
    k = torch.arange(N, device=device, dtype=dtype)
    wk = (-1) ** k * torch.sin(torch.pi * (2 * k + 1) / (2 * N))
    return wk


def barycentric_eval(x, *, values, roots, weights):
    """Evaluate barycentric formula at points x.

    Parameters
    ----------
    x: torch.Tensor
        Shape (*)
    values: torch.Tensor
        Shape (N,)
    roots: torch.Tensor
        Shape (N,)
    weights: torch.Tensor
        Shape (N,)

    Returns
    -------
    f: torch.Tensor
        Shape (*)
    """
    x = einops.rearrange(x, "... -> ... 1")
    a = weights / (x - roots)

    # FIXME avoid nan when x coincides with roots
    return (a * values).sum(dim=-1) / (a.sum(dim=-1))


def chebyshev_t_barycentric_eval(x, *, values):
    N = values.shape[0]

    roots = chebyshev_t_roots(N, device=values.device, dtype=values.dtype)
    weights = chebyshev_t_barycentric_interpolation_weights(N, device=values.device, dtype=values.dtype)

    return barycentric_eval(x, values=values, roots=roots, weights=weights)


def chebyshev_t_values_to_coefficients(fk, dim: int = -1):
    fk = fk.transpose(dim, -1)

    N = fk.shape[-1]
    j = torch.arange(0, N, dtype=fk.dtype, device=fk.device)
    delta_j0 = (j == 0).to(fk.dtype)
    c = ((2 - delta_j0) / (2 * N)) * _dct_ii_fft(fk)

    c = c.transpose(dim, -1)
    return c


def chebyshev_t_coefficients_to_values(c):
    N = c.shape[-1]
    j = torch.arange(0, N, dtype=c.dtype, device=c.device)
    delta_j0 = (j == 0).to(c.dtype)
    return _idct_ii_fft(c * (2 * N / (2 - delta_j0)))


# see https://en.wikipedia.org/wiki/Clenshaw_algorithm
def chebyshev_t_clenshaw_eval(x, a):
    # x: shape (*,)
    # a: shape (**,N)
    # output: shape (*, **)

    N = a.shape[-1]

    # NOTE in pytorch 2.5 this usage of einops.rearrange seems to prevent
    # torch.compile from generating code for dynamic shapes which causes
    # torch._dynamo.exc.Unsupported: cache_size_limit reached
    #    x = einops.rearrange(x, "... -> ... 1")
    x = x.unsqueeze(-1)

    bk_plus_one = torch.zeros_like(x)
    bk_plus_two = torch.zeros_like(x)

    # could probably unroll this somewhat if necessary
    for k in range(N - 1, 0, -1):
        bk = a[..., k] + 2 * x * bk_plus_one - bk_plus_two
        bk_plus_two = bk_plus_one
        bk_plus_one = bk

    # one more iteration to get b0
    bk = a[..., 0] + 2 * x * bk_plus_one - bk_plus_two

    return (0.5 * (a[..., 0] + bk - bk_plus_two)).squeeze(-1)


def from_cheb_domain(x, a, b):
    """Map x [-1, 1] to y in [a, b]."""
    return x * (b - a) / 2 + (b + a) / 2


def to_cheb_domain(y, a, b):
    """Map y in [a, b] to x in [-1,1]."""
    return (1 / (b - a)) * (2 * y - b - a)


def chebyshev_t_integral_operator(N: int, dtype=None, device=None):
    a = torch.cat(
        [
            torch.tensor(
                [
                    0.25,
                ],
                dtype=dtype,
                device=device,
            ),
            -0.5 * (1 / (torch.arange(2, N + 1, dtype=dtype, device=device) - 1)),
        ]
    )
    b = torch.cat(
        [
            torch.tensor([1, 0.25], dtype=dtype, device=device),
            0.5 * (1 / (torch.arange(2, N, dtype=dtype, device=device) + 1)),
        ]
    )
    I = (torch.diagflat(a, 1) + torch.diagflat(b, -1))[:, :-1]
    return I


def chebyshev_t_cumulative_integral_coefficients(
    coefficients: torch.Tensor, a: float = -1.0, b: float = 1.0, dim: int = -1, complement: bool = False
):
    """Compute the coefficients for the chebyshev series for the cummulative integral."""
    device = coefficients.device
    dtype = coefficients.dtype
    coefficients = coefficients.transpose(dim, -1)
    N = coefficients.shape[-1]
    I = chebyshev_t_integral_operator(N, device=device, dtype=dtype)
    c_int = torch.einsum("ij,...j->...i", I, coefficients)
    c_int *= (b - a) / 2

    if complement:
        int_b = c_int.sum(dim=-1)
        c_int = -1 * c_int
        c_int[..., 0] += int_b
    else:
        int_a = (c_int * (-1) ** torch.arange(N + 1, device=device, dtype=dtype)).sum(dim=-1)
        c_int[..., 0] -= int_a

    c_int = c_int.transpose(dim, -1)
    return c_int


class ChebyshevSeries:
    """Multidimensional chebyshev series representation."""

    def __init__(
        self,
        coefficients: torch.Tensor,
        a: Optional[list[float]],
        b: Optional[list[float]],
    ):
        d = coefficients.ndim

        assert d >= 0

        if a is None:
            a = [-1] * d

        if b is None:
            b = [1] * d

        self.coefficients = coefficients
        self.d = d
        self.a = a
        self.b = b

    @classmethod
    def fit(
        cls,
        f,
        d: int,
        order: Union[int, list[int]],
        a: Optional[list[float]] = None,
        b: Optional[list[float]] = None,
        device=None,
        dtype=None,
    ):
        if isinstance(order, int):
            order = [order] * d

        if a is None:
            a = [-1] * d

        if b is None:
            b = [1] * d

        y = []
        for i in range(d):
            shape = [order[i] if j == i else 1 for j in range(d)]
            xi = chebyshev_t_roots(order[i], device=device, dtype=dtype)
            yi = from_cheb_domain(xi, a[i], b[i]).view(*shape)
            y.append(yi)

        values = f(*y)

        c = values
        for i in range(d):
            c = chebyshev_t_values_to_coefficients(c, dim=i)

        return cls(c, a, b)

    def __call__(self, *args):
        assert len(args) == self.d

        out = self.coefficients
        for i in range(self.d - 1, -1, -1):
            xi = to_cheb_domain(args[i], self.a[i], self.b[i])
            out = chebyshev_t_clenshaw_eval(xi, out)

        return out

    def cumulative_integral(self, dim: int = -1, complement: bool = False):
        c_int = chebyshev_t_cumulative_integral_coefficients(
            self.coefficients, a=self.a[dim], b=self.b[dim], dim=dim, complement=complement
        )
        return ChebyshevSeries(c_int, self.a, self.b)
