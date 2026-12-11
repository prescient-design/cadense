from typing import Optional

import einops
import torch


def _weighted_mean(input: torch.Tensor, weights: torch.Tensor, dim: int = 0, keepdim: bool = False):
    a = torch.sum(input * weights, dim=dim, keepdim=True)
    b = torch.sum(weights, dim=dim, keepdim=True)
    out = a / b
    out[b == 0.0] = 0.0  # avoid nans for zero weights because they cause error in svd
    return out


def kabsch(
    x: torch.Tensor, y: torch.Tensor, *, weights: Optional[torch.Tensor] = None, driver: Optional[str] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute an optimal rotation and translation between two paired sets of points.

    Given tensors `x` and `y` find the rigid transformation `T = (t, r)`
    which minimizes the RMSD between x and T(y).

    Parameters
    ----------
    x : torch.Tensor
        Shape (*, N, D)
    y : torch.Tensor
        Shape (*, N, D)
    weights : Optional[torch.Tensor]
        Shape (*, N)

    where `*` is any number of batch dimension, `N` is the number of points in each batch
    and `D` is the number of "spatial" dimensions.

    Returns
    -------
    t: torch.Tensor
        Optimal translation. Shape (*, 3).
    r: torch.Tensor
        Optimal rotation matrix. Shape (*, 3, 3).
    """
    _, D = x.shape[-2:]
    assert y.shape == x.shape

    if weights is None:
        weights = torch.ones(*x.shape, dtype=x.dtype, device=x.device)
    else:
        weights = einops.repeat(weights, "... n -> ... n d", d=D)

    x_mu = _weighted_mean(x, weights, dim=-2, keepdim=True)
    y_mu = _weighted_mean(y, weights, dim=-2, keepdim=True)

    x_c = x - x_mu
    y_c = y - y_mu

    H = torch.einsum("...mi,...mj,...mj->...ij", y_c, x_c, weights)
    u, _, vh = torch.linalg.svd(H, driver=driver)

    r = torch.einsum("...ki,...jk->...ij", vh, u)  # V U^T

    # remove reflections
    # we adjust the last row because this corresponds to smallest singular value
    sign = torch.cat(
        [torch.ones(*x.shape[:-2], D - 1, device=x.device, dtype=x.dtype), torch.linalg.det(r).unsqueeze(-1)], dim=-1
    )
    r = torch.einsum("...ki,...k,...jk->...ij", vh, sign, u)  # V S U^T

    t = x_mu.squeeze(-2) - torch.einsum("...ij,...j->...i", r, y_mu.squeeze(-2))

    return t, r
