import numpy as np
import torch
from torch import nn


class RandomFourierEDM2(nn.Module):
    def __init__(self, dim_out: int = 32) -> None:
        """Random Fourier embedding from EDM2 (https://arxiv.org/abs/2312.02696).

        Parameters
        ----------
        dim_out: int
            embedding dimension

        """
        super().__init__()
        self.dim_out = dim_out

        self.f = nn.Parameter(torch.randn(dim_out), requires_grad=False)
        self.phi = nn.Parameter(torch.rand(dim_out), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the random fourier embedding."""
        proj_x = x.unsqueeze(-1) * self.f + self.phi
        return np.sqrt(2) * torch.cos(2 * np.pi * proj_x)


class MPLinear(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Magnitude-preserving linear layer from EDM2 (https://arxiv.org/abs/2312.02696).

        Parameters
        ----------
        in_channels: int
            input dimension
        out_channels: int
            output dimension

        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels))

    def forward(self, x: torch.Tensor, gain: int = 1) -> torch.Tensor:
        w = self.weight.to(torch.float32)
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize(w))  # forced weight normalization
        w = normalize(w)  # traditional weight normalization
        w = w * (gain / np.sqrt(w[0].numel()))  # magnitude-preserving scaling
        w = w.to(x.dtype)
        return x @ w.t()


def normalize(x: torch.Tensor, dim: int | None = None, eps: float = 1e-4):
    if dim is None:
        dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)
