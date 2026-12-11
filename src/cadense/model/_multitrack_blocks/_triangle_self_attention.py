from typing import Literal

import torch
from torch import nn

from cadense.nn import AxialDropout, Transition, TriangleAttention, TriangleMultiplicativeUpdate

from .._multitrack_io import MultiTrackBlockInput
from ._base import MultiTrackBlockBase


class TriangularSelfAttention(MultiTrackBlockBase):
    def __init__(self, d_2d_head_width: int, attention_impl: Literal["basic", "flex"] = "basic", **kwargs):
        """
        AF2 (https://doi.org/10.1038/s41586-021-03819-2) axial attention (AF2 algo 6 Pairstack).

        Parameters
        ----------
        d_hidden : int
            Dimension of the hidden layer.
        n_head : int
            Number of heads for the attention.
        **kwargs
            MultiTrackBlockBases parameters
        """
        # TODO: add geometric bias option
        super().__init__(**kwargs)
        self.attention_impl = attention_impl
        self.layernorm_2 = nn.LayerNorm(self.d_2d)

        assert self.d_2d % d_2d_head_width == 0
        d_2d_num_heads = self.d_2d // d_2d_head_width
        assert self.d_2d == d_2d_num_heads * d_2d_head_width
        assert self.d_2d % 2 == 0

        self.tri_mul_out = TriangleMultiplicativeUpdate(
            self.d_2d,
            self.d_2d,
            outgoing=True,
        )
        self.tri_mul_in = TriangleMultiplicativeUpdate(
            self.d_2d,
            self.d_2d,
            outgoing=False,
        )

        self.tri_att_start = TriangleAttention(
            self.d_2d,
            d_2d_head_width,
            d_2d_num_heads,
            inf=1e9,
            starting=True,
        )

        self.tri_att_end = TriangleAttention(
            self.d_2d,
            d_2d_head_width,
            d_2d_num_heads,
            inf=1e9,
            starting=False,
        )

        self.ffn = Transition(self.d_2d, 4)

        self.drop = nn.Dropout(self.dropout)
        self.row_drop = AxialDropout(self.dropout * 2, 2)
        self.col_drop = AxialDropout(self.dropout * 2, 1)

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        z2d = self.layernorm_2(mtb_input.z2d)

        single_mask = mtb_input.p.bb_mask

        # Axial attention with triangular bias.
        z2d = z2d + self.row_drop(self.tri_mul_out(z2d, single_mask=single_mask))
        z2d = z2d + self.row_drop(self.tri_mul_in(z2d, single_mask=single_mask))
        z2d = z2d + self.row_drop(
            self.tri_att_start(z2d, key_padding_mask=single_mask, attention_impl=self.attention_impl)
        )
        z2d = z2d + self.col_drop(
            self.tri_att_end(z2d, key_padding_mask=single_mask, attention_impl=self.attention_impl)
        )

        # MLP over pairs.
        z2d = z2d + self.ffn(z2d)

        mtb_input.z2d = z2d
        return mtb_input
