import math

import einops
import torch
from torch import nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim_out: int = 32, L_max=5_000) -> None:
        """SinusoidalPositionEmbeddings.

        Returns sinusoidal position embeddings.

        Parameters
        ----------
        dim_out : int
            Output dimension.
        L_max : int
            Maximum length.
        """
        super().__init__()
        self.dim_out = dim_out
        self.L_max = L_max

        position = torch.arange(L_max, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.dim_out, 2, dtype=torch.float, device=position.device)
            * -(torch.log(torch.tensor(10000.0, device=position.device)) / self.dim_out)
        )
        sin_term = torch.sin(position * div_term)
        if self.dim_out % 2 == 1:
            cos_term = torch.cos(position * div_term[:-1])
        else:
            cos_term = torch.cos(position * div_term)
        pos_enc = torch.cat([sin_term, cos_term], dim=-1)
        self.register_buffer("pos_enc", pos_enc)  # [L_max, dim_out]

    def forward(self, residue_index: torch.Tensor) -> torch.Tensor:
        """Perform gather operation on position encodings."""
        assert len(residue_index.shape) == 2
        B, L = residue_index.shape
        pos_enc = einops.repeat(self.pos_enc, "l d -> b l d", b=B)
        pos_enc = pos_enc.gather(1, residue_index.unsqueeze(-1).expand(-1, -1, self.dim_out))

        return pos_enc


class SinusoidalBasis(nn.Module):
    def __init__(self, dim_out: int = 32, xmax: float = 1.0):
        """Supply sinuisoidal basis at float value x in [0, xmax].

        Parameters
        ----------
        xmax: float
            maximum value of x
        d: int
            number of basis functions

        """
        super().__init__()
        self.xmax = xmax
        assert (dim_out % 2) == 0
        self.dim_out = dim_out  # number of basis functions
        self.prefactor = 2.0 / self.xmax
        self.register_buffer(
            "frequencies", torch.linspace(start=1.0, end=dim_out / 2.0, steps=int(dim_out // 2)) * math.pi
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x: torch.Tensor
            Shape (*)

        Returns
        -------
        torch.Tensor
            sinuisoidal basis
            Shape (*, d)
        """
        f = self.frequencies.expand(x.size() + (-1,))  # [*, d/2]
        arg = (x.unsqueeze(-1) / self.xmax).clamp(max=1.0) * f

        embedding = self.prefactor * torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)
        embedding = embedding.squeeze(1)
        return embedding
