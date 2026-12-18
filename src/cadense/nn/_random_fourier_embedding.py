import numpy as np
import torch
from torch import nn


class RandomFourierEmbedding(nn.Module):
    def __init__(self, dim_out: int = 32, log_scale: bool = False) -> None:
        """Random Fourier embedding of input x.

        Parameters
        ----------
        dim_out: int
            embedding dimension
        log_scale: bool
            whether to take log scale of the input

        """
        super().__init__()
        self.dim_out = dim_out
        self.log_scale = log_scale

        self.W = nn.Parameter(torch.randn(dim_out), requires_grad=False)
        self.b = nn.Parameter(torch.randn(dim_out), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the random fourier embedding."""
        if self.log_scale:
            x = torch.log(x + 1e-6)
        proj_x = x.unsqueeze(-1) * self.W + self.b

        return torch.cos(2 * np.pi * proj_x)
