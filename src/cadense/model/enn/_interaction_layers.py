from typing import Callable, Dict

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from cadense.utils import scatter, scatter_softmax

from ._mlp import MLP
from ._simple_layers import LayerNormLmax1, LinearSteerableTensorsLmax1
from ._steerable_tensors import SteerableTensorsLmax1
from ._symmetric_contraction import SymmetricContractionLmax1
from ._utils import get_xavier_initialized_tensor


class ENNInteractionLayerLmax1(torch.nn.Module):
    """module that performs message passing on steerable tensors.

    note: this module supports both sum-along-dim and scatter reduction schemes,
    where each scheme expects different inputs and shape.
    perhaps it'd be better to split this into two separate modules even if that ends up duplicating some code
    """

    def __init__(
        self,
    ):
        super().__init__()

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
        mask_edge: torch.Tensor,
        r_vec: torch.Tensor,
        src: torch.Tensor | None,
        dst: torch.Tensor | None = None,
    ) -> SteerableTensorsLmax1:
        """Forward pass of the interaction layer.

        Parameters
        ----------
        f_dst: SteerableTensorsLmax1 [B, L_dst, *]
            steerable tensors of destination nodes
        f_src: SteerableTensorsLmax1 [B, L_src, *]
            steerable tensors of source nodes
        e2d: torch.Tensor [B, L_dst, k, d_2d] or [B, L_dst, d_2d]
            collated 2d edge embeddings
        mask_edge: torch.Tensor [B, L_dst, k] or [B, L_dst]
            mask for edge
        r_vec: torch.Tensor [B, L_dst, k, 3] or [B, L_dst, 3]
            relative vectors to neighbors
        src: torch.Tensor [B, L_dst, k], optional
            source index used in `sum` reduction scheme
        dst: torch.Tensor, [B, L_dst], optional
            destination index used in `scatter` reduction scheme, by default None

        Returns
        -------
        SteerableTensorsLmax1
            updated steerable tensors
        """
        self._check_forward_preconditions(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)
        raise NotImplementedError

    def _check_forward_preconditions(self, f_dst, f_src, e2d, mask_edge, r_vec, src, dst):
        assert src is not None or dst is not None
        assert not (src is not None and dst is not None)
        if dst is not None:
            # we use this pattern for scatter reduction and message passing
            # from bb nodes to com nodes
            assert len(dst.size()) == 2
            assert f_dst.s.size() == f_src.s.size()


class ENNLayerLmax1(torch.nn.Module):
    """module that performs message passing on steerable tensors.

    note: reduction logic is handled in the interaction layer
    """

    def __init__(
        self,
        radial_embedding: Callable[..., torch.nn.Module],  # radial embedding module
        enn: Callable[..., torch.nn.Module],  # e3nn layer like Equiformer
        d_2d: int,  # dimension of 2d edge embeddings
        d_3d: int,  # number of scalar/vector channels
    ):
        super().__init__()
        self.radial_embedding = radial_embedding()
        self.d_2d = d_2d
        self.d_3d = d_3d
        self.d_radial = self.radial_embedding.d

        # mix 2d embeddings with radial embeddings
        if d_2d > 0:
            self.mlp_edge = MLP(
                nc_in=self.d_radial + d_2d,
                nc_out=self.d_radial,
                num_layers=2,
                nc_hidden=self.d_radial,
            )
        self.enn = enn(nc=self.d_3d, d_edge=self.d_radial)

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        mask_edge: torch.Tensor,
        geometry: Dict[str, torch.Tensor],
        src: torch.Tensor | None,
        dst: torch.Tensor | None,
        z2d: torch.Tensor | None,
    ) -> SteerableTensorsLmax1:
        r = geometry["r"]  # [*, k]
        r_vec = geometry["r_vec"]  # [*, k, 3]

        e2d = self.radial_embedding(r)  # [*, k, nc_radial]
        if self.d_2d > 0:
            e2d = torch.cat([e2d, z2d], dim=-1)  # [*, k, nc_radial + d_2d]
            e2d = self.mlp_edge(e2d)  # [*, k, nc_radial]

        # perform message passing
        # todo: this would be a good place to apply activation checkpointing
        f_dst = self.enn(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)

        return f_dst


class EquiformerLmax1(ENNInteractionLayerLmax1):
    """implement the Equiformer message passing layer tailored for l_max=1 steerable tensors."""

    def __init__(
        self,
        nc: int,  # number of channels, same for both scalars and vectors and inputs/outputs
        n_heads: int,  # number of heads
        d_edge: int,  # dimension of input edge embeddings
        ff_mul: int,  # dim of feedforward layer = ff_mult * nc_s
        init_mixer: Callable[..., torch.nn.Module],
        reduction_method: str = "sum",  # sum vs scatter
        nc_middle: int = None,  # middle channel dim for mixer
    ):
        super().__init__()
        self.nc = nc
        self.n_heads = n_heads
        assert nc % n_heads == 0, "nc must be divisible by n_heads"
        self.d_edge = d_edge
        self.ff_mul = ff_mul
        self.reduction_method = reduction_method
        assert reduction_method in ["sum", "scatter"]

        # layer norms
        self.layer_norm_attn_src = LayerNormLmax1(nc, nc)
        self.layer_norm_attn_dst = LayerNormLmax1(nc, nc)

        # initial mixing
        self.linear_src = LinearSteerableTensorsLmax1(nc, nc, nc, nc, bias_scalar=True)
        self.linear_dst = LinearSteerableTensorsLmax1(nc, nc, nc, nc, bias_scalar=True)
        self.nc_by_head = nc // n_heads  # ex: 32 = 128 / 4
        nc_middle = 2 * self.nc if nc_middle is None else nc_middle
        # use modules like MultiHeadFCTP
        self.init_mixer = init_mixer(nc, nc, nc_middle, nc_middle, n_heads)

        # pre-attn dtp with spherical harmonics
        nc_s_out_by_head = 3 * self.nc_by_head  # ex: 96
        nc_v_out_by_head = self.nc_by_head  # ex: 32
        self.pre_attn_dtp_linear = DTPByHead(nc_middle, nc_middle, nc_s_out_by_head, nc_v_out_by_head, n_heads, d_edge)

        self.attn_message_linear = MultiHeadLinearSteerableTensorsLmax1(
            2 * self.nc_by_head,
            2 * self.nc_by_head,
            self.nc_by_head,
            self.nc_by_head,
            n_heads,
        )
        self.attn_logits = AttnLogitsLmax1(n_heads, self.nc_by_head)
        self.linear_attn_final = LinearSteerableTensorsLmax1(nc, nc, nc, nc, bias_scalar=True, zero_init=True)
        self.ff = AttnFeedForwardLmax1(nc, ff_mul)

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
        mask_edge: torch.Tensor,
        r_vec: torch.Tensor,
        src: torch.Tensor | None,
        dst: torch.Tensor | None = None,
    ) -> SteerableTensorsLmax1:
        self._check_forward_preconditions(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)

        batch_size = f_src.batch_size

        # -------- start of attn module
        f0 = f_dst.clone()  # for skip connection
        f_dst = self.layer_norm_attn_dst(f_dst)
        f_src = self.layer_norm_attn_src(f_src)

        # ---- initial mixing
        # i/j <-> dst/src
        f_dst = self.linear_dst(f_dst)
        f_src = self.linear_src(f_src)
        # gather op
        f_src = f_src.gather(src)  # this is no op if src is None
        f_dst = f_dst.expand_as(f_src)  # this is no op if dst is None
        # flatten batch dims
        f_src = f_src.reshape(-1)  # [N, nc_s], [N, 3, nc_v]
        f_dst = f_dst.reshape(-1)  # [N, nc_s], [N, 3, nc_v]
        # apply mixer: f_src, f_dst -> f
        f = self.init_mixer(f_src, f_dst)  # [h, N, nc_middle], [h, N, 3, nc_middle]

        # ---- pre attn dtp with sh
        e2d = e2d.reshape(-1, e2d.size(-1))  # [N, d_edge]
        r_vec = r_vec.reshape(-1, 3)  # [N, 3]
        f = self.pre_attn_dtp_linear(f, r_vec, e2d)

        # ---- split scalars (grouped by head)
        s = f.s  # [h, N, 3 * nc_by_head]
        v = f.v  # [h, N, 3, nc_by_head]
        s_attn, gate_v, s = rearrange(s, "h N (c m) -> c h N m", c=3)

        # ---- compute messages
        # gate nonlinearities
        s = F.silu(s)  # [h, N, nc_by_head]
        v = torch.sigmoid(gate_v).unsqueeze(-2) * v  # [h, N, 3, nc_by_head]

        # last tensor prod
        r_vec = r_vec[None, :, :, None]  # [1, N, 3, 1]
        ss = s
        sv = s.unsqueeze(-2) * r_vec
        vs = v
        vv = (v * r_vec).mean(-2)
        s = torch.cat([ss, vv], dim=-1)  # [h, N, 2 * nc_by_head]
        v = torch.cat([sv, vs], dim=-1)  # [h, N, 3, 2 * nc_by_head]

        # apply linear
        f_msg = SteerableTensorsLmax1(s, v, batch_size=s.size()[:2])
        f_msg = self.attn_message_linear(f_msg)  # [h, N, nc_by_head], [h, N, 3, nc_by_head]

        # ---- apply attention
        z_ij = self.attn_logits(s_attn)  # [h, N]
        # todo: we may need smooth weighting depending on a radial cutoff
        if self.reduction_method == "sum":
            # reshape to [H, B, L, k] and compute attn scores
            B, L, k = src.size()
            z_ij = rearrange(z_ij, "h (B L k) -> h B L k", B=B, L=L, k=k)
            mask_edge = mask_edge.unsqueeze(0)  # [1, B, L, k]
            z_ij = z_ij - (1.0 - mask_edge) * 1e6  # [H, B, L, k]; mask out non-edges
            a_ij = F.softmax(z_ij, dim=-1)  # [H, B, L, k]; attn score
            a_ij = a_ij * mask_edge  # [H, B, L, k]; mask out non-edges, to be sure
            # reshape f
            s_ij = f_msg.s  # [h, N, nc_by_head]
            v_ij = f_msg.v  # [h, N, 3, nc_by_head]
            s_ij = rearrange(s_ij, "h (B L k) m -> h B L k m", B=B, L=L, k=k)
            v_ij = rearrange(v_ij, "h (B L k) l m -> h B L k l m", B=B, L=L, k=k)
            # apply attn
            s = (a_ij.unsqueeze(-1) * s_ij).sum(dim=3)  # [H, B, L, nc_by_head]
            s = rearrange(s, "h b l m -> b l (h m)")  # [B, L, H * nc_by_head]
            v = (a_ij[..., None, None] * v_ij).sum(dim=3)  # [H, B, L, 3, nc_by_head]
            v = rearrange(v, "h b l k m -> b l k (h m)")  # [B, L, 3, H * nc_by_head]
        else:  # scatter
            # dst is group index [B, L]
            B, L = batch_size
            z_ij = rearrange(z_ij, "h (B L) -> h B L", B=B, L=L)
            mask_edge = mask_edge.unsqueeze(0)  # [1, B, L]
            z_ij = z_ij - (1.0 - mask_edge) * 1e6  # [H, B, L]; mask out non-edges
            dst_ = dst.unsqueeze(0).expand(self.n_heads, -1, -1)  # [H, B, L]
            a_ij = scatter_softmax(z_ij, dst_, dim=-1, dim_size=L)
            a_ij = a_ij * mask_edge  # [H, B, L]; mask out non-edges, to be sure
            # reshape f
            s_ij = f_msg.s  # [h, N, nc_by_head]
            v_ij = f_msg.v  # [h, N, 3, nc_by_head]
            s_ij = rearrange(s_ij, "h (B L) m -> h B L m", B=B, L=L)
            v_ij = rearrange(v_ij, "h (B L) l m -> h B L l m", B=B, L=L)
            # apply attn: most of the outputs will be zero-padded, which is fine
            s = scatter(a_ij.unsqueeze(-1) * s_ij, dst_, dim=2, dim_size=L)  # [H, B, L, nc_by_head]
            s = rearrange(s, "h b l m -> b l (h m)")  # [B, L, nc]
            v = scatter(a_ij[..., None, None] * v_ij, dst_, dim=2, dim_size=L)  # [H, B, L, 3, nc_by_head]
            v = rearrange(v, "h b l k m -> b l k (h m)")  # [B, L, 3, H * nc_by_head]
            # need to gather using dst=group_index as now the results are scattered
            s = s.gather(1, repeat(dst, "...->... c", c=s.size(-1)))
            v = v.gather(1, repeat(dst, "...->... 3 c", c=v.size(-1)))

        f = self.linear_attn_final(SteerableTensorsLmax1(s, v, batch_size=[B, L]))

        # -- skip connection
        f = f.add(f0)

        # ---- feed-forward block
        f = self.ff(f)

        return f


class AttnLogitsLmax1(torch.nn.Module):
    """module that computes logits before softmax.

    note: different from the original equifold implementation, which applies
    softplus to the output of the linear layer. instead, here we apply
    layer norm, leaky relu, and linear.
    """

    def __init__(self, n_heads, nc_by_head):
        super().__init__()
        self.n_heads = n_heads
        self.nc_by_head = nc_by_head
        self.leaky_relu = torch.nn.LeakyReLU(0.1)
        self.layer_norm = torch.nn.LayerNorm(nc_by_head)  # normalize over last dim
        # no bias as in paper
        self.linear = torch.nn.Linear(nc_by_head, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the module.

        Parameters
        ----------
        x: torch.Tensor
            shape [h, N, nc_by_head]

        Returns
        -------
        torch.Tensor
            shape [h, N]
        """
        x = self.layer_norm(x)
        x = self.leaky_relu(x)
        x = self.linear(x).squeeze(-1)

        return x


class AttnFeedForwardLmax1(torch.nn.Module):
    def __init__(
        self,
        nc: int,  # number of channels, same for both scalars and vectors and inputs/outputs
        ff_mul: int,  # dim of feedforward layer = ff_mult * nc_s
    ):
        super().__init__()
        self.nc = nc
        self.ff_mul = ff_mul
        self.layer_norm = LayerNormLmax1(nc, nc)
        self.ff1 = LinearSteerableTensorsLmax1(nc, nc, 2 * ff_mul * nc, ff_mul * nc, bias_scalar=True)
        self.ff2 = LinearSteerableTensorsLmax1(ff_mul * nc, ff_mul * nc, nc, nc, bias_scalar=True, zero_init=True)

    def forward(self, f: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        """Forward pass of the module.

        Parameters
        ----------
        f: SteerableTensorsLmax1
            steerable tensors

        Returns
        -------
        SteerableTensorsLmax1
            updated steerable tensors
        """
        f0 = f.clone()  # for skip connection
        f = self.layer_norm(f)
        f = self.ff1(f)

        # gate nonlinearities
        s, v = f.s, f.v  # [*, 2 nc], [*, 3, nc]
        offset = self.ff_mul * self.nc
        gate_v = s[..., offset:]  # [*, nc]
        s = F.silu(s[..., :offset])  # [*, nc]
        v = torch.sigmoid(gate_v).unsqueeze(-2) * v  # [*, 3, nc]

        # ff2
        f = SteerableTensorsLmax1(s, v, batch_size=f.batch_size)
        f = self.ff2(f)

        # skip
        f = f.add(f0)

        return f


class DTPByHead(torch.nn.Module):
    def __init__(self, nc_s_in, nc_v_in, nc_s_out, nc_v_out, n_heads, d_edge) -> None:
        """depth-wise tensor product with spherical harmonics.

        use an MLP to compute weights for tensor product; typically,
        just radial distance embedding is used as input to the MLP,
        but here we consider more general edge embeddings.
        """
        super().__init__()
        assert nc_s_in == nc_v_in
        self.nc_s_in = nc_s_in
        self.nc_v_in = nc_v_in
        self.n_heads = n_heads
        self.dim_post_dtp = 2 * nc_s_in
        self.weight_numel = 4 * nc_s_in * n_heads
        self.d_edge = d_edge

        # determine tp out shapes
        self.nc_s_out = nc_s_out
        self.nc_v_out = nc_v_out

        self.mlp = MLP(d_edge, self.weight_numel, 2, d_edge)

        # weights for linear
        self.linear = MultiHeadLinearSteerableTensorsLmax1(
            self.dim_post_dtp, self.dim_post_dtp, self.nc_s_out, self.nc_v_out, n_heads
        )

    def forward(self, f: SteerableTensorsLmax1, r_vec: torch.Tensor, e2d: torch.Tensor) -> SteerableTensorsLmax1:
        """Forward pass of the module.

        Parameters
        ----------
        f: SteerableTensorsLmax1 [h, N, nc_s_in], [h, N, 3, nc_v_in]
            steerable tensors with h heads
        r_vec: torch.Tensor [N, 3]
            normalized vectors
        e2d: torch.Tensor [N, d_edge]
            2d edge embeddings

        Returns
        -------
        SteerableTensorsLmax1 [h, N, nc_s_out], [h, N, 3, nc_v_out]
            updated steerable tensors
        """
        weights = self.mlp(e2d)  # [N, self.weight_numel]
        w_ss, w_sv, w_vs, w_vv = rearrange(weights, "q (c h m) -> c h q m", c=4, h=self.n_heads)

        # tensor product
        s, v = f.s, f.v  # [h, N, nc_s_in], [h, N, 3, nc_v_in]
        r_vec = r_vec[None, :, :, None]  # [1, N, 3, 1]
        ss = w_ss * s
        sv = w_sv.unsqueeze(-2) * s.unsqueeze(-2) * r_vec
        vs = w_vs.unsqueeze(-2) * v
        vv = w_vv * (v * r_vec).mean(-2)
        s = torch.cat([ss, vv], dim=-1)
        v = torch.cat([sv, vs], dim=-1)
        f = SteerableTensorsLmax1(s, v, batch_size=f.batch_size)

        # apply linear
        f = self.linear(f)

        return f


class MultiHeadFCTP(torch.nn.Module):
    def __init__(self, nc_s_in, nc_v_in, nc_s_out, nc_v_out, n_heads) -> None:
        """multi-headed fully connected tensor product.

        first rearrange input tensors to multi-head format
        and then perform tensor product. use channel-last format.
        """
        super().__init__()
        assert nc_s_in == nc_v_in
        self.nc_s_in = nc_s_in
        self.nc_v_in = nc_v_in
        self.nc_by_head = nc_s_in // n_heads
        self.nc_tp_by_head = 2 * self.nc_by_head**2
        self.n_heads = n_heads
        self.nc_s_out = nc_s_out
        self.nc_v_out = nc_v_out
        self.linear = MultiHeadLinearSteerableTensorsLmax1(
            self.nc_tp_by_head,
            self.nc_tp_by_head,
            self.nc_s_out,
            self.nc_v_out,
            n_heads,
        )

    def forward(self, f_dst: SteerableTensorsLmax1, f_src: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        """Forward pass of the module.

        Parameters
        ----------
        f_dst: SteerableTensorsLmax1 [N, nc_s_in], [N, 3, nc_v_in]
            steerable tensors of destination nodes
        f_src: SteerableTensorsLmax1 [N, nc_s_in], [N, 3, nc_v_in]
            steerable tensors of source nodes

        Returns
        -------
        SteerableTensorsLmax1 [N, nc_s_out], [N, 3, nc_v_out]
            updated steerable tensors
        """
        N = f_dst.batch_size[0]

        # i/j <-> dst/src
        s_i, v_i = f_dst.s, f_dst.v
        s_j, v_j = f_src.s, f_src.v
        assert s_i.size() == s_j.size()
        assert v_i.size() == v_j.size()
        assert s_i.size(-1) == self.nc_s_in
        assert v_i.size(-1) == self.nc_v_in

        s_i = rearrange(s_i, "i (h m) -> h i m ()", h=self.n_heads)
        s_j = rearrange(s_j, "j (h n) -> h j () n", h=self.n_heads)
        v_i = rearrange(v_i, "i k (h m) -> h i k m ()", h=self.n_heads)
        v_j = rearrange(v_j, "j k (h n) -> h j k () n", h=self.n_heads)

        # all vs all tensor prod; memory expensive and slow?
        ss = rearrange(s_i * s_j, "h ij m n -> h ij (m n)")
        sv = rearrange(s_i.unsqueeze(-3) * v_j, "h ij k m n -> h ij k (m n)")
        vs = rearrange(v_i * s_j.unsqueeze(-3), "h ij k m n -> h ij k (m n)")
        vv = rearrange((v_i * v_j).mean(-3), "h ij m n -> h ij (m n)")
        s_ij = torch.cat([ss, vv], dim=-1)  # [n_head, N, nc_tp_by_head]
        v_ij = torch.cat([sv, vs], dim=-1)  # [n_head, N, 3, nc_tp_by_head]

        # apply linear
        f = SteerableTensorsLmax1(s_ij, v_ij, batch_size=[self.n_heads, N])
        f = self.linear(f)

        return f


class MultiHeadDTP(torch.nn.Module):
    def __init__(self, nc_s_in, nc_v_in, nc_s_out, nc_v_out, n_heads) -> None:
        """multi-headed depthwise tensor product.

        first rearrange input tensors to multi-head format
        and then perform tensor product. use channel-last format.
        """
        super().__init__()
        assert nc_s_in == nc_v_in
        self.nc_s_in = nc_s_in
        self.nc_v_in = nc_v_in
        self.nc_by_head = nc_s_in // n_heads
        self.nc_tp_by_head = 2 * self.nc_by_head
        self.n_heads = n_heads
        self.nc_s_out = nc_s_out
        self.nc_v_out = nc_v_out
        self.linear = MultiHeadLinearSteerableTensorsLmax1(
            self.nc_tp_by_head,
            self.nc_tp_by_head,
            self.nc_s_out,
            self.nc_v_out,
            n_heads,
        )

    def forward(self, f_dst: SteerableTensorsLmax1, f_src: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        """Forward pass of the module.

        Parameters
        ----------
        f_dst: SteerableTensorsLmax1 [N, nc_s_in], [N, 3, nc_v_in]
            steerable tensors of destination nodes
        f_src: SteerableTensorsLmax1 [N, nc_s_in], [N, 3, nc_v_in]
            steerable tensors of source nodes

        Returns
        -------
        SteerableTensorsLmax1 [N, nc_s_out], [N, 3, nc_v_out]
            updated steerable tensors
        """
        N = f_dst.batch_size[0]

        # i/j <-> dst/src
        s_i, v_i = f_dst.s, f_dst.v
        s_j, v_j = f_src.s, f_src.v
        assert s_i.size() == s_j.size()
        assert v_i.size() == v_j.size()
        assert s_i.size(-1) == self.nc_s_in
        assert v_i.size(-1) == self.nc_v_in

        s_i = rearrange(s_i, "i (h m) -> h i m", h=self.n_heads)
        s_j = rearrange(s_j, "j (h m) -> h j m", h=self.n_heads)
        v_i = rearrange(v_i, "i k (h m) -> h i k m", h=self.n_heads)
        v_j = rearrange(v_j, "j k (h m) -> h j k m", h=self.n_heads)

        # depthwise tensor prod
        ss = s_i * s_j  # [n_head, N, nc_by_head]
        sv = s_i.unsqueeze(-2) * v_j  # [n_head, N, 3, nc_by_head]
        vs = v_i * s_j.unsqueeze(-2)  # [n_head, N, 3, nc_by_head]
        vv = (v_i * v_j).mean(-2)  # [n_head, N, nc_by_head]
        s_ij = torch.cat([ss, vv], dim=-1)  # [n_head, N, nc_tp_by_head]
        v_ij = torch.cat([sv, vs], dim=-1)  # [n_head, N, 3, nc_tp_by_head]

        # apply linear
        f = SteerableTensorsLmax1(s_ij, v_ij, batch_size=[self.n_heads, N])
        f = self.linear(f)

        return f


class MultiHeadLinearSteerableTensorsLmax1(torch.nn.Module):
    def __init__(self, nc_s_in, nc_v_in, nc_s_out, nc_v_out, n_heads) -> None:
        """multi-headed linear transformation for steerable tensors.

        use channel-last format
        """
        super().__init__()
        self.nc_s_in = nc_s_in
        self.nc_v_in = nc_v_in
        self.nc_s_out = nc_s_out
        self.nc_v_out = nc_v_out
        self.n_heads = n_heads

        # scalar
        w_s = get_xavier_initialized_tensor((n_heads, nc_s_out, nc_s_in), gain=1)
        self.w_s_init = torch.nn.Parameter(w_s)
        self.b_s_init = torch.nn.Parameter(torch.zeros((n_heads, nc_s_out)))
        # vector
        w_v = get_xavier_initialized_tensor((n_heads, nc_v_out, nc_v_in), gain=1)
        self.w_v_init = torch.nn.Parameter(w_v)

    def forward(self, f: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        """Forward pass of the module.

        Parameters
        ----------
        f: SteerableTensorsLmax1
            steerable tensors

        Returns
        -------
        SteerableTensorsLmax1
            updated steerable tensors
        """
        s = (
            torch.einsum("h m n, h N n -> h N m", self.w_s_init, f.s) + self.b_s_init[:, None, :]
        )  # [n_head, N, nc_s_out]
        v = torch.einsum("h m n, h N k n -> h N k m", self.w_v_init, f.v)  # [n_head, N, 3, nc_v_out]

        return SteerableTensorsLmax1(s, v, batch_size=f.batch_size)


class MessageAggregationLmax1(torch.nn.Module):
    """Common message aggregation module for GVP and TFN layers.

    Parameters
    ----------
        reduction_method: str
            sum vs scatter

    """

    def __init__(
        self,
        reduction_method: str,
    ):
        super().__init__()
        self.reduction_method = reduction_method
        assert reduction_method in ["sum", "scatter"]

    def _sum_reduction(self, f_msg: SteerableTensorsLmax1, mask_edge: torch.Tensor, src: torch.Tensor):
        """Sum reduction scheme."""
        B, L, k = src.size()

        # --- unpack and reshape message
        s_ij = f_msg.s  # [N, nc]
        v_ij = f_msg.v  # [N, 3, nc]
        s_ij = rearrange(s_ij, "(B L k) m -> B L k m", B=B, L=L, k=k)  # [B, L, k, nc]
        v_ij = rearrange(v_ij, "(B L k) l m -> B L k l m", B=B, L=L, k=k)  # [B, L, k, 3, nc]

        # --- mask edges and sum over dim=2
        s = (mask_edge.unsqueeze(-1) * s_ij).sum(dim=2)  # [B, L, nc]
        v = (mask_edge.unsqueeze(-1).unsqueeze(-1) * v_ij).sum(dim=2)  # [B, L, 3, nc]

        return s, v

    def _scatter_reduction(self, f_msg: SteerableTensorsLmax1, mask_edge: torch.Tensor, dst: torch.Tensor):
        """Scatter reduction scheme."""
        B, L = mask_edge.size()
        dst_ = dst.expand(-1, -1)  # [B, L]

        # --- unpack and reshape message
        s_ij = f_msg.s  # [N, nc]
        v_ij = f_msg.v  # [N, 3, nc]

        s_ij = rearrange(s_ij, "(B L) m -> B L m", B=B, L=L)
        v_ij = rearrange(v_ij, "(B L) l m -> B L l m", B=B, L=L)

        # --- mask edges and scatter over dim=1
        s = scatter(mask_edge.unsqueeze(-1) * s_ij, dst_, dim=1, dim_size=L)  # [B, L, nc]
        v = scatter(mask_edge.unsqueeze(-1).unsqueeze(-1) * v_ij, dst_, dim=1, dim_size=L)  # [B, L, 3, nc]

        # --- gather ops
        s = s.gather(1, repeat(dst, "...->... c", c=s.size(-1)))
        v = v.gather(1, repeat(dst, "...->... 3 c", c=v.size(-1)))

        return s, v

    def forward(
        self,
        f_msg: SteerableTensorsLmax1,
        mask_edge: torch.Tensor,
        src: torch.Tensor = None,
        dst: torch.Tensor = None,
    ):
        if self.reduction_method == "sum":
            return self._sum_reduction(f_msg, mask_edge, src)
        else:
            return self._scatter_reduction(f_msg, mask_edge, dst)


class GVPConvolutionLayerLmax1(ENNInteractionLayerLmax1):
    """Standard GVP-GNN layer e.g. https://github.com/chaitjo/geometric-gnn-dojo/blob/main/models/layers/gvp_layer.py.

    Parameters
    ----------
    nc: int
        number of channels, same for both scalars and vectors and inputs/outputs

    d_edge: int
        dimension of input edge embeddings

    reduction_method: str
        sum vs scatter

    residual: bool
        whether to use residual connection

    """

    def __init__(
        self,
        nc: int,
        d_edge: int,
        reduction_method: str,
        residual: bool = True,
        num_gvp_layers: int = 3,
    ):
        super().__init__()
        self.edge_dim = d_edge
        self.residual = residual
        self.reduction_method = reduction_method
        assert reduction_method in ["sum", "scatter"]

        # --- Linear layers for GVP
        self.nc = nc
        nc_in_wh = [2 * nc] + [nc] * (num_gvp_layers - 1)
        nc_in_ws = [3 * nc + self.edge_dim] + [2 * nc] * (num_gvp_layers - 1)
        nc_in_wv = [nc] * num_gvp_layers

        self.Whs = torch.nn.ModuleList(torch.nn.Linear(nc_in_wh[i], nc, bias=False) for i in range(num_gvp_layers))
        self.Wss = torch.nn.ModuleList(
            torch.nn.Linear(nc_in_ws[i], 2 * nc)
            for i in range(num_gvp_layers)  # extra nc for gating
        )
        self.Wvs = torch.nn.ModuleList(torch.nn.Linear(nc_in_wv[i], nc, bias=False) for i in range(num_gvp_layers))

        # --- message aggregation
        self.message_aggregation = MessageAggregationLmax1(reduction_method)

        # --- readout
        self.linear_out = LinearSteerableTensorsLmax1(nc, nc, nc, nc)
        self.layer_norm = LayerNormLmax1(nc, nc)

    def norm_no_nan(
        self,
        x: torch.Tensor,
        axis: int = -2,
        keepdims: bool = False,
        eps: float = 1e-8,
        sqrt: bool = True,
    ):
        out = torch.clamp(torch.sum(torch.square(x), axis, keepdims), min=eps)
        return torch.sqrt(out) if sqrt else out

    def compute_message(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
    ):
        """Compute message for multiple GVP layers."""
        m_s = torch.cat([f_dst.s, f_src.s, e2d], dim=-1)  # initialize scalar message
        m_v = torch.cat([f_dst.v, f_src.v], dim=-1)  # initialize vector message

        for Wh, Ws, Wv in zip(self.Whs, self.Wss, self.Wvs):
            vh = Wh(m_v)
            vh_norm = self.norm_no_nan(vh)
            m_s = Ws(torch.cat([m_s, vh_norm], dim=-1))
            m_v = Wv(vh)

            # apply activation functions (e3nn-like gated activation for vectors)
            m_s, gate_v = m_s.split(self.nc, dim=-1)
            m_v = m_v * torch.sigmoid(gate_v).unsqueeze(-2)
            m_s = F.silu(m_s)

        return SteerableTensorsLmax1(m_s, m_v)  # [N,nc], [N, 3, nc]

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
        mask_edge: torch.Tensor,
        r_vec: torch.Tensor,
        src: torch.Tensor | None,
        dst: torch.Tensor | None = None,
    ) -> SteerableTensorsLmax1:
        """Forward pass of GVP module (standard ENNInteractionLayerLmax1 forward pass -- see parent class for docstring)."""
        batch_size = f_dst.batch_size
        f0 = f_dst.clone() if self.residual else None

        # check preconditions
        self._check_forward_preconditions(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)

        # gather op
        f_src = f_src.gather(src)
        f_dst = f_dst.expand_as(f_src)

        # reshape features
        f_src = f_src.reshape(-1)  # [N, nc], [N, 3, nc]
        f_dst = f_dst.reshape(-1)  # [N, nc], [N, 3, nc]
        e2d = e2d.reshape(-1, e2d.size(-1))  # [N, d_edge]
        f_msg = self.compute_message(f_dst, f_src, e2d)

        # --- aggregate messages
        s, v = self.message_aggregation(f_msg, mask_edge, src, dst)

        # --- update node features
        f_upd = SteerableTensorsLmax1(s, v, batch_size=batch_size)

        # --- residual connection
        if self.residual:
            f_upd = f_upd.add(f0)  # residual update

        # --- linear out
        f_upd = self.linear_out(f_upd)

        # --- layer norm
        f_upd = self.layer_norm(f_upd)

        return f_upd


class MACELayerLmax1(ENNInteractionLayerLmax1):
    """MACE Layer adapted from https://github.com/ACEsuit/mace-layer/tree/main specifically for Lmax1, paper: https://arxiv.org/abs/2206.07697.

    Allows for experimentation of higher body-order correlations (but currently not higher order angular features).

    Note:
       - The TFN layer is implemented alongside as a simple 'interaction' layer, but any can be used.
       - Self-connections are not treated in this implementation.
       - The symmetric contraction implemented is given for Lmax1 and considers only nc_s_in = nc_s_out and nc_v_in = nc_v_out. This can be generalized.

    Parameters
    ----------
        interaction: torch.nn.Module
           interaction layer (e.g. TFNConvLayerLmax1 partial)
        correlation: int
            correlation -- related to body-order of message passing
        d_edge: int
             edge embedding dimension
        nc: int
            number of channels for both scalars and vectors

    """

    def __init__(
        self,
        interaction: Callable[..., ENNInteractionLayerLmax1],
        nc: int,
        d_edge: int,
        correlation: int,
        use_linear: bool = True,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.interaction = interaction(nc=nc, d_edge=d_edge)
        self.contraction = SymmetricContractionLmax1(nc=nc, tp_type="dw", correlation=correlation)

        self.use_linear = use_linear
        if self.use_linear:
            self.linear_sc = LinearSteerableTensorsLmax1(nc, nc, nc, nc, bias_scalar=False)
            self.linear_h = LinearSteerableTensorsLmax1(nc, nc, nc, nc, bias_scalar=False)
        self.layer_norm = layer_norm
        if self.layer_norm:
            self.layer_norm = LayerNormLmax1(nc, nc)

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
        mask_edge: torch.Tensor,
        r_vec: torch.Tensor,
        src: torch.Tensor | None,
        dst: torch.Tensor | None = None,
    ) -> SteerableTensorsLmax1:
        # for residual connection
        f0 = f_dst.clone()

        # check preconditions
        self._check_forward_preconditions(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)

        # Apply tensor product convolution
        f = self.interaction(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)  # Construct 2-body basis (Eq. 8)

        # Reshape f for symmetric contraction
        f = f.reshape(-1)  # [N, nc], [N, 3, nc]

        # Apply symmetric contraction
        f = self.contraction(f)

        # Reshape f
        f = f.reshape(f_dst.batch_size)

        # --- Apply linear to features
        if self.use_linear:
            f = self.linear_h(f)
        # --- Apply residual connection and linear (Eq. 12)
        if self.use_linear:
            f0 = self.linear_sc(f0)

        f = f.add(f0)

        # --- (optional) layer normalization
        if self.layer_norm:
            f = self.layer_norm(f)

        return f  # skip linear out


class TFNConvLayerLmax1(ENNInteractionLayerLmax1):
    """Tensor Field Networks convolutional layer (https://arxiv.org/pdf/1802.08219) for l_max=1 steerable tensors.

    Parameters
    ----------
    nc: int
        number of channels, same for both scalars and vectors and inputs/outputs
    d_edge: int
        edge embedding dimension
    reduction_scheme: str
        sum or scatter
    mlp_layers: int
        number of layers for MLP

    """

    def __init__(
        self,
        nc: int,  # number of channels, same for both scalars and vectors and inputs/outputs
        d_edge: int,  # radial basis and e2d embeddings
        reduction_scheme: str,  # todo: change to method
        mlp_layers: int = 2,
        use_linear: bool = True,
    ):
        super().__init__()
        self.mlp_out_dim = 4 * nc  # see weight_numel in DTPByHead
        self.edge_feats_dim = d_edge
        self.reduction_scheme = reduction_scheme
        self.nc = nc

        self.fc = MLP(
            nc_in=d_edge,
            nc_out=self.mlp_out_dim,
            num_layers=mlp_layers,
            nc_hidden=d_edge,
            nonlinearity=F.silu,
            add_layer_norm=True,
        )
        self.linear_msg = LinearSteerableTensorsLmax1(2 * nc, 2 * nc, 2 * nc, nc)
        self.layer_norm = LayerNormLmax1(nc, nc)
        self.use_linear = use_linear
        if self.use_linear:
            self.linear_final = LinearSteerableTensorsLmax1(nc, nc, nc, nc)
        self.message_aggregation = MessageAggregationLmax1(reduction_scheme)

    def forward(
        self,
        f_dst: SteerableTensorsLmax1,
        f_src: SteerableTensorsLmax1,
        e2d: torch.Tensor,
        mask_edge: torch.Tensor,
        r_vec: torch.Tensor,
        src: torch.Tensor | None,
        dst: torch.Tensor | None = None,
    ) -> SteerableTensorsLmax1:
        """Forward pass of TFN module (standard ENNInteractionLayerLmax1 forward pass -- see parent class for docstring)."""
        # for update
        f0 = f_dst.clone()

        # check preconditions
        self._check_forward_preconditions(f_dst, f_src, e2d, mask_edge, r_vec, src, dst)

        # gather op
        f_src = f_src.gather(src)

        # --- reshape features
        f_src = f_src.reshape(-1)  # [N, nc], [N, 3, nc]
        e2d = e2d.reshape(-1, e2d.size(-1))  # [N, d_edge]

        # --- Compute weights
        weights = self.fc(e2d)  # [N, self.mlp_out_dim]

        # --- Reshape
        w_ss, w_sv, w_vs, w_vv = rearrange(weights, "q (c m) -> c q m", c=4)  # [N, 4, nc]

        # --- reshape r_vec
        r_vec = r_vec.reshape(-1, 3)  # [N, 3]
        r_vec = r_vec.unsqueeze(-1)  # [N, 3, 1]
        s, v = f_src.s, f_src.v  # [N, nc], [N, 3, nc]

        ss = w_ss * s
        sv = w_sv.unsqueeze(-2) * s.unsqueeze(-2) * r_vec
        vs = w_vs.unsqueeze(-2) * v
        vv = w_vv * (v * r_vec).mean(-2)
        s = torch.cat([ss, vv], dim=-1)  # [N, 2 * nc]
        v = torch.cat([sv, vs], dim=-1)  # [N, 3, 2 * nc]

        # --- linear before message aggregation
        f_msg = SteerableTensorsLmax1(s, v, batch_size=s.size()[:1])
        f_msg = self.linear_msg(f_msg)  # [N, nc], [N, 3, nc]

        # --- aggregate messages
        s, v = self.message_aggregation(f_msg, mask_edge, src, dst)

        # Apply gated activation
        s, gate_v = s.split(self.nc, dim=-1)
        s = F.silu(s)
        v = v * torch.sigmoid(gate_v).unsqueeze(-2)

        # Apply layer normalization
        f = SteerableTensorsLmax1(s, v, batch_size=f0.batch_size)
        f = self.layer_norm(f)

        # Apply linear out
        if self.use_linear:
            f = self.linear_final(f)

        # --- residual connection
        f = f.add(f0)

        return f
