import torch
from torch import Tensor


def rbf_multitrack(D: Tensor, D_min: float = 0.0, D_count: int = 32, D_sigma: float = 1.0) -> Tensor:
    """
    Radial basis function for multi-track.

    Parameters
    ----------
    D : tensor
        Distance tensor.
    D_min : float
        Minimum distance.
    D_count : int
        Count of distance bins.
    D_sigma : float
        Sigma of the distance bins.
    """
    # Distance radial basis function
    D_max = D_min + (D_count - 1) * D_sigma
    D_mu = torch.linspace(D_min, D_max, D_count, device=D.device)
    D_mu = D_mu[None, :]
    D_expand = torch.unsqueeze(D, -1)
    rbf = torch.exp(-(((D_expand - D_mu) / D_sigma) ** 2))
    return rbf
