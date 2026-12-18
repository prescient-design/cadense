import torch
import torch.nn as nn

from ._adaptive_layernorm import AdaLN
from ._linear import Linear


class Transition(nn.Module):
    """FFN with SwiGLU activation and LayerNorm."""

    def __init__(
        self,
        n_channels: int,
        channel_multiplier: int,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(n_channels)

        d_hidden = n_channels * channel_multiplier
        self.linear_a = Linear(n_channels, d_hidden, bias=False, init="glorot")
        self.linear_b = Linear(n_channels, d_hidden, bias=False, init="glorot")
        self.linear_out = Linear(d_hidden, n_channels, bias=False, init="final")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        a = self.linear_a(x)
        b = self.linear_b(x)
        x = self.linear_out(torch.nn.functional.silu(a) * b)
        return x


class ConditionedTransition(nn.Module):
    """FFN with SwiGLU activation, Adaptive LayerNorm, and gating."""

    def __init__(
        self,
        n_channels: int,
        n_channels_cond: int,
        channel_multiplier: int,
    ):
        super().__init__()
        self.layer_norm = AdaLN(n_channels, n_channels_cond)

        d_hidden = n_channels * channel_multiplier
        self.linear_a = Linear(n_channels, d_hidden, bias=False, init="glorot")
        self.linear_b = Linear(n_channels, d_hidden, bias=False, init="glorot")
        self.linear_out = Linear(d_hidden, n_channels, bias=False, init="final")

        # initialization according to adaLN-Zero <https://arxiv.org/abs/2212.09748>
        self.linear_gate = Linear(n_channels_cond, n_channels, init="final")
        nn.init.constant_(self.linear_gate.bias, -2.0)

    def forward(self, x: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x, x_cond)
        a = self.linear_a(x)
        b = self.linear_b(x)
        x = self.linear_out(torch.nn.functional.silu(a) * b)
        x = torch.nn.functional.sigmoid(self.linear_gate(x_cond)) * x
        return x
