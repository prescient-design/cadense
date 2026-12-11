# PyTorch port of scipy.optimize._chandrupatla._chandrupatla from SciPy v1.15.3.
# Copyright (c) 2001-2002 Enthought, Inc. 2003-2024, SciPy Developers.
# SPDX-License-Identifier: BSD-3-Clause
# The full license is distributed in cadense/licenses/SciPy.license.
from collections.abc import Callable

import torch
from torch import Tensor


def _bracket_result(x1, x2, f1, f2, atol, rtol):
    root = torch.where(f1.abs() < f2.abs(), x1, x2)
    width = (x2 - x1).abs()
    tolerance = atol + rtol * root.abs()
    converged = (f1 == 0) | (f2 == 0) | (width < tolerance)
    return root, width, tolerance, converged


# Allow eager execution for additional layouts if PyTorch's compilation cache fills.
@torch.compile(dynamic=True)
def _chandrupatla_step(x1, x2, f1, f2, trial, value, active, atol, rtol):
    valid = torch.isfinite(trial) & ~torch.isnan(value)
    update = active & valid
    same_sign = torch.signbit(value) == torch.signbit(f1)
    # x1 and x2 bracket the root. x3 is the endpoint displaced by this trial.
    x3, f3 = torch.where(same_sign, x1, x2), torch.where(same_sign, f1, f2)
    x2, f2 = torch.where(update & ~same_sign, x1, x2), torch.where(update & ~same_sign, f1, f2)
    x1, f1 = torch.where(update, trial, x1), torch.where(update, value, f1)
    root, width, tolerance, converged = _bracket_result(x1, x2, f1, f2, atol, rtol)

    # SciPy's acceptance test for inverse quadratic interpolation (paper, Fig. 1).
    xi = (x1 - x2) / (x3 - x2)
    phi = (f1 - f2) / (f3 - f2)
    interpolate = (1 - torch.sqrt(1 - xi) < phi) & (phi < torch.sqrt(xi))
    alpha = (x3 - x1) / (x2 - x1)
    quadratic = f1 / (f1 - f2) * f3 / (f3 - f2) - alpha * f1 / (f3 - f1) * f2 / (f2 - f3)
    fraction = torch.where(interpolate & torch.isfinite(quadratic), quadratic, 0.5)
    margin = 0.5 * tolerance / width
    fraction = torch.clamp(fraction, min=margin, max=1 - margin)
    return x1, x2, f1, f2, root, fraction, converged, active & ~valid


def find_root_chandrupatla(
    f: Callable[[Tensor], Tensor],
    x0: Tensor,
    x1: Tensor,
    rtol: float | None = None,
    atol: float | None = None,
    max_iter: int = 100,
):
    """Find an elementwise root between two real, finite endpoints on the input device.

    An exact zero or a bracket narrower than ``atol + rtol * abs(root)`` converges.
    The defaults are two machine epsilons for ``atol`` and one for ``rtol``.
    Metadata counts trial evaluations per element, excluding the initial endpoints.
    At the iteration limit the result is the endpoint with the smaller residual.
    A nonfinite trial position or NaN trial value gives NaN and a false convergence flag.
    """
    dtype = torch.promote_types(x0.dtype, x1.dtype)
    if dtype.is_complex:
        raise TypeError("Chandrupatla requires real bracket endpoints.")
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    x1, x2 = torch.broadcast_tensors(x0.to(dtype), x1.to(dtype))
    x1, x2, f1, f2 = torch.broadcast_tensors(x1, x2, f(x1), f(x2))
    bracketed = (f1 == 0) | (f2 == 0) | (torch.signbit(f1) != torch.signbit(f2))
    assert (torch.isfinite(x1) & torch.isfinite(x2) & ~torch.isnan(f1) & ~torch.isnan(f2) & bracketed).all(), (
        "Each pair of endpoints must bracket a root."
    )
    eps = torch.finfo(f1.dtype).eps
    atol = 2 * eps if atol is None else atol
    rtol = eps if rtol is None else rtol
    root, _, _, converged = _bracket_result(x1, x2, f1, f2, atol, rtol)
    failed = torch.zeros_like(converged)
    iterations = torch.zeros_like(root, dtype=torch.long)
    fraction = torch.full_like(root, 0.5)

    for _ in range(max_iter):
        active = ~(converged | failed)
        if not active.any():
            break
        trial = torch.where(active, x1 + fraction * (x2 - x1), root)
        x1, x2, f1, f2, root, fraction, converged, invalid = _chandrupatla_step(
            x1, x2, f1, f2, trial, f(trial), active, atol, rtol
        )
        failed = failed | invalid
        iterations = iterations + active

    return root.masked_fill(failed, torch.nan), {"converged": converged & ~failed, "iterations": iterations}
