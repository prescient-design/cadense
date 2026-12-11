import einops
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int64
from torch import Tensor
from torch.nn import LayerNorm

from cadense.nn import Linear
from cadense.utils._typing import jaxtyped_debug


class TriangleMultiplicativeUpdate(nn.Module):
    def __init__(self, c_z: int, c_hidden: int, outgoing: bool = True):
        super().__init__()

        self.c_z = c_z
        self.c_hidden = c_hidden
        self.outgoing = outgoing

        self.linear_a_p = Linear(self.c_z, self.c_hidden)
        self.linear_a_g = Linear(self.c_z, self.c_hidden, init="gating")
        self.linear_b_p = Linear(self.c_z, self.c_hidden)
        self.linear_b_g = Linear(self.c_z, self.c_hidden, init="gating")

        self.linear_g = Linear(self.c_z, self.c_z, init="gating")
        self.linear_z = Linear(self.c_hidden, self.c_z, init="final")

        self.layer_norm_in = LayerNorm(self.c_z)
        self.layer_norm_out = LayerNorm(self.c_hidden)

    @jaxtyped_debug
    def forward(
        self,
        z: Float[Tensor, "B L L C"],
        src: Int64[Tensor, "B L K"] | None = None,
        single_mask: Bool[Tensor, "B L"] | None = None,
        pair_mask: Bool[Tensor, "B L L"] | None = None,
    ) -> Float[Tensor, "B L L C"]:
        C = z.shape[-1]

        z = self.layer_norm_in(z)

        if not self.outgoing:
            z = einops.rearrange(z, "... i j c -> ... j i c")

        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1], dtype=bool)

        if single_mask is not None:
            # combine with outer product of single mask
            # NOTE this occurs before gather
            pair_mask = pair_mask & einops.einsum(single_mask, single_mask, "... i, ... j -> ... i j")

        a = pair_mask[..., None] * torch.nn.functional.sigmoid(self.linear_a_g(z)) * self.linear_a_p(z)
        b = pair_mask[..., None] * torch.nn.functional.sigmoid(self.linear_b_g(z)) * self.linear_b_p(z)

        if src is not None:
            a = torch.gather(a, dim=-2, index=einops.repeat(src, "... -> ... C", C=C))
            b = torch.gather(b, dim=-2, index=einops.repeat(src, "... -> ... C", C=C))

        g = torch.nn.functional.sigmoid(self.linear_g(z))

        x = einops.einsum(a, b, "... i k c, ... j k c -> ... i j c")

        if not self.outgoing:
            x = einops.rearrange(x, "... i j c -> ... j i c")

        x = self.layer_norm_out(x)
        x = self.linear_z(x)
        return g * x
