from typing import Tuple

import torch


def compute_r_and_r_vec(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-3) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute distances and normalized vectors between two sets of points for every pair.

    Parameters
    ----------
    x: torch.Tensor [B, N, 3]
        The first set of points.
    y: torch.Tensor [B, M, 3]
        The second set of points.
    eps: float, optional
        A small value to avoid division by zero, by default 1e-3

    Returns
    -------
    Tuple[Tensor, torch.Tensor] [B, N, M], [B, N, M, 3]
        The distances and normalized vectors.
    """
    r_vec = x[:, None, :, :] - y[:, :, None, :]  # [B, N, M, 3]
    r = torch.norm(r_vec, dim=-1).clamp(min=eps)  # [B, N, M]
    r_vec = r_vec / r[:, :, :, None]  # [B, N, M, 3]

    return r, r_vec


def compute_r_and_r_vec_linear(
    x: torch.Tensor, y: torch.Tensor, eps: float = 1e-3
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute distances and normalized vectors between two sets of points in an elmentwise fashion.

    Parameters
    ----------
    x: torch.Tensor [B, L, 3]
        The first set of points.
    y: torch.Tensor [B, L, 3]
        The second set of points.
    eps: float, optional
        A small value to avoid division by zero, by default 1e-6

    Returns
    -------
    Tuple[Tensor, torch.Tensor] [B, L], [B, L, 3]
        The distances and normalized vectors.
    """
    r_vec = x - y  # [B, L, 3]
    r = torch.norm(r_vec, dim=-1).clamp(min=eps)  # [B, L]
    r_vec = r_vec / r[:, :, None]  # [B, L, 3]

    return r, r_vec


def gumbel_softmax_topk(
    propensity: torch.Tensor, k: int, temperature: float = 1.0, dim: int = -1, generator: torch.Generator | None = None
):
    """Gumbel-softmax top k sampling.

    Parameters
    ----------
    propensity: torch.Tensor
        propensity
    temperature: float
        temperature
    dim: int
        dimension for applying softmax and sampling
    generator: torch.Generator | None = None
        random generator

    Returns
    -------
    torch.Tensor
        top k indices
    """
    propensity = propensity / propensity.sum(dim=dim, keepdim=True)  # normalize to class probabilities
    logits = torch.log(propensity + 1e-9)  # add small value to avoid log(0)

    # Gumbel-softmax sampling and perturb logits
    # u = torch.rand(*logits.shape, device=logits.device, dtype=logits.dtype, generator=generator)
    u = torch.rand_like(logits)
    z = -torch.log(-torch.log(u))
    # TODO: check if this is correct
    y = z + (logits / temperature)

    return torch.topk(y, k, dim=dim, largest=True).indices
