from typing import Literal

import einops

from cadense.nn import ConditionedAttention, Transition

from .._multitrack_io import MultiTrackBlockInput
from ._base import MultiTrackBlockBase


class AttentionPairBias(MultiTrackBlockBase):
    def __init__(self, d_hidden: int, inf: float = 1e9, attention_impl: Literal["basic", "flex"] = "basic", **kwargs):
        """
        AttentionPairBias + Transition update of 1d features ala AF3, algo 17, 24 (https://www.nature.com/articles/s41586-024-07487-w).

        Parameters
        ----------
        d_hidden : int
            Dimension of the hidden layer in attention block; will be used to calc num_heads=d_1d // d_hidden.
        **kwargs
            MultiTrackBlockBases parameters
        """
        super().__init__(**kwargs)
        self.d_1d_num_heads = self.d_1d // d_hidden
        self.d_hidden = d_hidden
        self.inf = inf
        self.attention_impl = attention_impl

        self.conditioned_attention = ConditionedAttention(
            c_s=self.d_1d,
            c_s_cond=self.d_2d,
            c_z=self.d_2d,
            c_hidden=d_hidden,
            no_heads=self.d_1d_num_heads,
            inf=inf,
            attention_impl=attention_impl,
            use_adaptive_conditiong=False,
        )

        self.transition_1d = Transition(self.d_1d, 4)

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        z1d = mtb_input.z1d  # [B, L, d_1d]
        z2d = mtb_input.z2d  # [B, L, L, d_2d]
        mask = mtb_input.p.bb_mask  # [B, L] # batch of boolean masks where 1=valid, 0=padding position;
        mask = einops.repeat(mask, "... l -> ... h k l", h=self.d_1d_num_heads, k=z1d.shape[1])  # [B, num_heads, L, L]

        s = self._checkpoint(
            self.conditioned_attention,
            s=z1d,  # [B, L, d_1d]
            s_cond=None,
            z=z2d,  # [B, L, L, d_2d]
            mask=mask,  # [B, num_heads, L, L]
        )

        z1d = z1d + s  # [B, L, d_1d]
        z1d = z1d + self._checkpoint(self.transition_1d, z1d)  # [B, L, d_1d]

        return mtb_input
