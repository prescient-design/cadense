import math
from typing import Literal

import einops
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int64
from torch import Tensor
from torch.nn import LayerNorm

from cadense.utils._typing import jaxtyped_debug

from ._linear import Linear
from .functional._attention import (
    _attention_impl_basic,
    _attention_impl_flex,
)


class Attention(nn.Module):
    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_hidden: int,
        no_heads: int,
        gating: bool = True,
    ):
        super().__init__()

        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.gating = gating

        # DISCREPANCY: c_hidden is not the per-head channel dimension, as
        # stated in the supplement, but the overall channel dimension.

        self.linear_q = Linear(self.c_q, self.c_hidden * self.no_heads, bias=False, init="glorot")
        self.linear_k = Linear(self.c_k, self.c_hidden * self.no_heads, bias=False, init="glorot")
        self.linear_v = Linear(self.c_v, self.c_hidden * self.no_heads, bias=False, init="glorot")
        self.linear_o = Linear(self.c_hidden * self.no_heads, self.c_q, init="final")

        self.linear_g = None
        if self.gating:
            # the init scheme opens most of the gates
            self.linear_g = Linear(self.c_q, self.c_hidden * self.no_heads, init="gating")

    @jaxtyped_debug
    def forward(
        self,
        q_x: Float[Tensor, "B L L C"],
        kv_x: Float[Tensor, "B L K C"],
        bias: Float[Tensor, " B #L H L K"] | None = None,
        attn_mask: Bool[Tensor, "B L H L K"] | None = None,
        key_padding_mask: Bool[Tensor, "B L K"] | None = None,
        inf: float | None = None,
        attention_impl: Literal["basic", "flex"] = "basic",
    ) -> Tensor:
        # TODO fuse linears?
        q = einops.rearrange(self.linear_q(q_x), "... q (h c) -> ... h q c", h=self.no_heads)
        k = einops.rearrange(self.linear_k(kv_x), "... k (h c) -> ... h k c", h=self.no_heads)
        v = einops.rearrange(self.linear_v(kv_x), "... k (h c) -> ... h k c", h=self.no_heads)
        q /= math.sqrt(self.c_hidden)

        if attention_impl == "basic":
            o = _attention_impl_basic(
                q, k, v, bias=bias, attn_mask=attn_mask, key_padding_mask=key_padding_mask, inf=inf
            )
        elif attention_impl == "flex":
            o = _attention_impl_flex(
                q, k, v, bias=bias, attn_mask=attn_mask, key_padding_mask=key_padding_mask, inf=inf
            )

        o = einops.rearrange(o, "... h q c -> ... q (h c)")

        if self.linear_g is not None:
            g = torch.nn.functional.sigmoid(self.linear_g(q_x))
            o = o * g

        o = self.linear_o(o)

        return o


class TriangleAttention(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        starting: bool = True,
        inf: float = 1e9,
        attention_impl: Literal["basic", "flex"] = "basic",
    ):
        super().__init__()
        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.starting = starting
        self.inf = inf
        self.attention_impl = attention_impl

        self.layer_norm = LayerNorm(self.c_in)
        self.linear = Linear(c_in, self.no_heads, bias=False, init="normal")

        self.mha = Attention(self.c_in, self.c_in, self.c_in, self.c_hidden, self.no_heads)

    @jaxtyped_debug
    def forward(
        self,
        x: Float[Tensor, "B L L C1"],
        src: Int64[Tensor, "B L K"] | None = None,
        bias: Float[Tensor, "B L L H"] | None = None,
        attn_mask: Bool[Tensor, "B L L"] | None = None,
        key_padding_mask: Bool[Tensor, "B L"] | None = None,
        attention_impl: Literal["basic", "flex"] | None = None,
        inf: float | None = None,
        use_triangle_bias: bool = True,
    ) -> Float[Tensor, "B L L C2"]:
        B, L, _, C = x.shape

        attention_impl = self.attention_impl if attention_impl is None else attention_impl

        if not self.starting:
            x = einops.rearrange(x, "... i j c -> ... j i c")

        x = self.layer_norm(x)

        if attn_mask is None:
            attn_mask = torch.ones(B, L, L, dtype=bool, device=x.device)
        elif not self.starting:
            attn_mask = einops.rearrange(attn_mask, "... i j -> ... j i")

        if key_padding_mask is not None:
            # combine with outer product of single mask
            # NOTE this occurs before gather
            attn_mask = attn_mask & einops.einsum(key_padding_mask, key_padding_mask, "... i, ... j -> ... i j")

        if src is not None:
            x_g = torch.gather(x, dim=-2, index=einops.repeat(src, "... -> ... C", C=C))
            bias = (
                torch.gather(bias, dim=-2, index=einops.repeat(src, "... -> ... H", H=self.no_heads))
                if bias is not None
                else None
            )
            attn_mask = torch.gather(attn_mask, dim=-1, index=src) if attn_mask is not None else None
        else:
            x_g = x

        # explicitly repeat instead of relying on broadcasting because we rely on generic bias score_mod for flex attention
        # NOTE this should not allocate
        attn_mask = einops.repeat(attn_mask, "... i j -> ... l h i j", h=self.no_heads, l=L)

        if use_triangle_bias:
            tri_bias = self.linear(x_g)

            if bias is None:
                bias = tri_bias
            else:
                bias = bias + tri_bias

        if bias is not None:
            # explicitly repeat instead of relying on broadcasting because we rely on generic bias score_mod for flex attention
            # NOTE this should not allocate
            bias = einops.repeat(bias, "... i j h -> ... l h i j", l=L)

        x = self.mha(
            q_x=x,
            kv_x=x_g,
            bias=bias,
            attn_mask=attn_mask,
            key_padding_mask=None,
            inf=inf,
            attention_impl=attention_impl,
        )

        if not self.starting:
            x = einops.rearrange(x, "... i j c -> ... j i c")

        return x
