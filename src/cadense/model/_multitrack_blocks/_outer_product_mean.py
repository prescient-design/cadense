import torch
from torch import nn

from .._multitrack_io import MultiTrackBlockInput
from ._base import MultiTrackBlockBase


class OuterProductMean(MultiTrackBlockBase):
    def __init__(self, **kwargs):
        """
        Update the z2d embeddings from z1d embeddings.

        Parameters
        ----------
        **kwargs
            MultiTrackBlockBases parameters
        """
        super().__init__(**kwargs)
        inner_dim = self.d_2d // 2

        self.layernorm_1 = nn.LayerNorm(self.d_1d)
        self.proj = nn.Linear(self.d_1d, inner_dim * 2, bias=True)
        self.o_proj = nn.Linear(2 * inner_dim, self.d_2d, bias=True)
        self.dropout = nn.Dropout(self.dropout)

        torch.nn.init.zeros_(self.proj.bias)
        torch.nn.init.zeros_(self.o_proj.bias)

    def _proj_outer(self, z1d):
        s = self.proj(z1d)
        q, k = s.chunk(2, dim=-1)

        prod = q[:, None, :, :] * k[:, :, None, :]
        diff = q[:, None, :, :] - k[:, :, None, :]

        x = torch.cat([prod, diff], dim=-1)
        x = self.o_proj(x)
        return x

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        assert len(mtb_input.z1d.shape) == 3
        z1d = self.layernorm_1(mtb_input.z1d)

        x = self._checkpoint(self._proj_outer, z1d)

        x = self.dropout(x)
        z2d = mtb_input.z2d + x

        mtb_input.z2d = z2d

        return mtb_input
