from typing import Literal

import einops
import torch
from torch import nn

from ._adaptive_layernorm import AdaLN
from ._linear import Linear
from ._triangle_attention import Attention


class ConditionedAttention(nn.Module):
    def __init__(
        self,
        c_s: int,
        c_s_cond: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        inf: float = 1e9,
        attention_impl: Literal["basic", "flex"] = "basic",
        use_adaptive_conditiong: bool = False,
    ):
        super().__init__()

        self.c_s = c_s
        self.c_s_cond = c_s_cond
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.inf = inf
        self.attention_impl = attention_impl
        self.use_adaptive_conditiong = use_adaptive_conditiong

        self.linear_gate = None
        if use_adaptive_conditiong:
            self.layer_norm = AdaLN(self.c_s, self.c_s)
            self.linear_gate = Linear(self.c_s_cond, self.c_s, init="final")
            nn.init.constant_(self.linear_gate.bias, -2.0)
        else:
            self.layer_norm = nn.LayerNorm(self.c_s)

        self.mha = Attention(self.c_s, self.c_s, self.c_s, self.c_hidden, self.no_heads, gating=True)

        self.proj_2d = nn.Sequential(
            nn.LayerNorm(self.c_z),
            Linear(self.c_z, self.no_heads, bias=False, init="final"),
        )

    def forward(
        self,
        s: torch.Tensor,
        s_cond: torch.Tensor | None,
        z: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward function.

        Parameters
        ----------
            s:
                [*, N_res, C_s] single representation
            z:
                [*, N_res, N_res, C_z] pair representation
            mask:
                [*, N_res] mask

        Returns
        -------
            [*, N_res, C_s] single representation
        """
        if self.use_adaptive_conditiong:
            s = self.layer_norm(s, s_cond)
        else:
            s = self.layer_norm(s)

        bias = self.proj_2d(z)
        bias = einops.rearrange(bias, "b ... h -> b h ...")

        s = self.mha(
            q_x=s,
            kv_x=s,
            bias=bias,
            attn_mask=mask,
            key_padding_mask=None,
            inf=self.inf,
            attention_impl=self.attention_impl,
        )

        if self.linear_gate is not None and s_cond is not None:
            g = torch.nn.functional.sigmoid(self.linear_gate(s_cond))
            s = g * s
        return s
