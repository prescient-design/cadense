import torch
import torch.nn as nn

from ._linear import Linear


class AdaLN(nn.Module):
    def __init__(self, in_dim: int, conditioning_dim: int):
        """Adaptive LayerNorm from AF3."""
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim, elementwise_affine=False, bias=False)
        self.conditioning_norm = nn.LayerNorm(conditioning_dim, bias=False)
        self.conditioning_scale = Linear(conditioning_dim, in_dim)
        self.conditioning_bias = Linear(conditioning_dim, in_dim, bias=False)

    def forward(self, x: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x_cond = self.conditioning_norm(x_cond)
        x = torch.nn.functional.sigmoid(self.conditioning_scale(x_cond)) * x + self.conditioning_bias(x_cond)
        return x
