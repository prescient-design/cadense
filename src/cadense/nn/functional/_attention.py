import einops
import torch
from jaxtyping import Bool, Float
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from cadense.utils._typing import jaxtyped_debug


def make_axial_attention_block_mask(mask_1d: Bool[Tensor, "B L"]) -> BlockMask:
    # create block mask for applying axial attention to shape [B, L, L, C]
    B, L = mask_1d.shape

    def mask_mod(b, h, q_idx, kv_idx):
        # NOTE batch index is actually index into combined B*L axis
        #        b_, l_ = torch.unravel_index(b, (B, L))
        b_ = b // L
        l_ = b % L
        return mask_1d[b_, l_] & mask_1d[b_, q_idx] & mask_1d[b_, kv_idx]

    block_mask = create_block_mask(mask_mod, B=B * L, H=None, Q_LEN=L, KV_LEN=L)

    return block_mask


@jaxtyped_debug
def _attention_impl_basic(
    q: Float[Tensor, "*B H Q C"],
    k: Float[Tensor, "*B H K C"],
    v: Float[Tensor, "*B H K C"],
    bias: Float[Tensor, "*B H Q K"] | None = None,
    attn_mask: Bool[Tensor, "*B H Q K"] | None = None,
    key_padding_mask: Bool[Tensor, "*B K"] | None = None,
    inf: float | None = None,
) -> Float[Tensor, "*B H Q C"]:
    dtype = q.dtype
    inf = torch.finfo(dtype).max if inf is None else inf

    a = einops.einsum(q, k, "... h q c, ... h k c -> ... h q k")

    if key_padding_mask is not None:
        key_padding_mask = einops.rearrange(key_padding_mask, "... k -> ... 1 1 k")
        if attn_mask is None:
            attn_mask = key_padding_mask
        else:
            attn_mask = attn_mask & key_padding_mask

    if bias is not None:
        a = a + bias

    if attn_mask is not None:
        a.masked_fill_(~attn_mask, -inf)

    a = torch.nn.functional.softmax(a, dim=-1)

    o = einops.einsum(a, v, "... h q k, ... h k c -> ... h q c")

    return o


@jaxtyped_debug
def _attention_impl_flex(
    q: Float[Tensor, "*B H Q C"],
    k: Float[Tensor, "*B H K C"],
    v: Float[Tensor, "*B H K C"],
    bias: Float[Tensor, "*B H Q K"] | None = None,
    attn_mask: Bool[Tensor, "*B H Q K"] | None = None,
    key_padding_mask: Bool[Tensor, "*B K"] | None = None,
    block_mask: BlockMask | None = None,
    kernel_options=None,
    inf: float | None = None,
) -> Float[Tensor, "*B H Q C"]:
    batch_size = q.shape[:-3]
    Q = q.shape[-2]
    H = q.shape[-3]
    K = k.shape[-2]

    # dtype = q.dtype
    # inf = torch.finfo(dtype).max if inf is None else inf
    # FIXME compiled flex attention has problems if inf is too large
    inf = 1e9 if inf is None else inf

    # FIXME don't really want to materialize this if we don't need to
    if bias is None:
        bias = torch.zeros(*batch_size, H, Q, K, dtype=q.dtype, device=q.device)

    if attn_mask is not None:
        bias = torch.where(~attn_mask, -inf, bias)

    if key_padding_mask is not None:
        bias = torch.where(~einops.repeat(key_padding_mask, "... k -> ... 1 1 k"), -inf, bias)

    def score_mod(score, b, h, q_idx, k_idx):
        return score + bias[b, h, q_idx, k_idx]

    # combine batch dimensions
    if len(batch_size) > 1:
        q = einops.rearrange(q, "... h q c -> (...) h q c").contiguous()
        k = einops.rearrange(k, "... h k c -> (...) h k c").contiguous()
        v = einops.rearrange(v, "... h k c -> (...) h k c").contiguous()
        bias = einops.rearrange(bias, "... h q k -> (...) h q k").contiguous() if bias is not None else None

        attn_mask = einops.rearrange(attn_mask, "... h q k -> (...) h q k") if attn_mask is not None else None

        key_padding_mask = (
            einops.rearrange(key_padding_mask, "... k -> (...) k") if key_padding_mask is not None else None
        )

    o = flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask, scale=1, kernel_options=kernel_options)

    # unpack batch dimensions
    o = o.view(*batch_size, *o.shape[1:])

    return o
