from typing import Optional

import einops
import torch


def weighted_scatter_mean(input: torch.Tensor, group: torch.Tensor, weights: Optional[torch.Tensor] = None):
    """Calculate the grouped mean of the input along the second to last dimension.

    Parameters
    ----------
    input: torch.Tensor
        Shape [...,N,D]
    group: torch.Tensor
        Shape [...,N]
    weights: torch.Tensor
        Shape [...,N]

    Returns
    -------
    mean: torch.Tensor
        Shape [...,N,D]
    """
    N, D = input.shape[-2:]

    assert input.ndim >= 2
    assert group.ndim == input.ndim - 1
    assert group.shape[-1] == N

    if weights is None:
        weights = torch.ones_like(input)
    else:
        weights = einops.repeat(weights, "... -> ... D", D=D)

    assert input.shape == weights.shape

    group = einops.repeat(group, "... -> ... D", D=D)

    numerator = torch.scatter_reduce(
        torch.zeros_like(input),
        dim=-2,
        index=group,
        src=input * weights,
        reduce="sum",
        include_self=False,
    )
    denominator = torch.scatter_reduce(
        torch.zeros_like(input),
        dim=-2,
        index=group,
        src=weights,
        reduce="sum",
        include_self=False,
    )

    # avoid nans in output
    out = torch.where(denominator > 0, numerator / denominator, 0)

    return out
