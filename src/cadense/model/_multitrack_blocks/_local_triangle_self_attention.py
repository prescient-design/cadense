from typing import Literal

import einops
import torch
from torch import Tensor, nn

from cadense.nn import (
    AxialDropout,
    Linear,
    Transition,
    TriangleAttention,
    TriangleMultiplicativeUpdate
)
from cadense.nn.functional import bb_xyz_to_t2d, get_backbone_coords
from cadense.utils import GraphGenerator, gumbel_softmax_topk

from .._multitrack_io import MultiTrackBlockInput
from ._base import MultiTrackBlockBase


def _random_graph_w_seq_neighbors(
    S: int, n_seq_neighbors: int, tri_mask: Tensor, chain_index: Tensor, residue_index: Tensor
):
    B, L = chain_index.shape
    tri_mask_idx = tri_mask == 1.0
    propensity = torch.ones((B, L, L), device=chain_index.device)
    # NOTE: handle masked residues by setting their propensity to 0
    propensity.masked_fill_(~tri_mask_idx, 0.0)

    is_same_chain = chain_index[:, None] == chain_index[:, :, None]  # [B, L, L]
    is_near_residue = torch.abs(residue_index[:, None] - residue_index[:, :, None]) <= n_seq_neighbors  # [B, L, L]
    is_seq_neighbor = is_same_chain & is_near_residue & tri_mask_idx
    propensity.masked_fill_(is_seq_neighbor, 1e6)

    src = gumbel_softmax_topk(
        propensity=propensity,
        k=min(S, L),
        temperature=1.0,
        dim=-1,
    )
    return src


class LocalTriangularSelfAttention(MultiTrackBlockBase):
    def __init__(
        self,
        d_2d_head_width: int,
        k: int,
        S: int,
        graph_type: Literal["knn", "random", "knn_plus_random"] = "knn_plus_random",
        n_seq_neighbors: int = 4,
        use_geometric_bias: bool = False,
        attention_impl: Literal["basic", "flex"] = "basic",
        **kwargs,
    ):
        """Axial attention with local triangle attention blocks.

        Ref:
            1. Proteus (https://www.biorxiv.org/content/10.1101/2024.02.10.579791v3)
            2. AF3 algo 17 (https://www.nature.com/articles/s41586-024-07487-w)

        Includes options for biasing with (2D) geometric features.

        Parameters
        ----------
        d_2d_head_width : int
            Width of the heads for the 2D attention.
        k : int
            Number of nearest neighbors in geometric graph.
        S : int
            Number of total neighbors in graph, whether geometric or strictly random.
        graph_type: Literal["knn", "random", "knn_plus_random"]
            Type of geometric graph to generate. Options are currently local k-neighborhood graph, random, or k-neighborhood plus random graph (ala Chroma).
        n_seq_neighbors : int
            Number of sequence neighbors to include in the geometric graph.
        use_geometric_bias : bool
            Whether to add geometric bias to the triangle attention. Must be true to use geometric graphs.
        **kwargs
            MultiTrackBlockBases parameters
        """
        super().__init__(**kwargs)
        self.attention_impl = attention_impl
        self.k = k
        self.S = S
        self.graph_type = graph_type
        self.n_seq_neighbors = n_seq_neighbors
        self.use_geometric_bias = use_geometric_bias

        self.graph_generator = GraphGenerator(
            k=self.k,
            S=self.S,
            graph_type=graph_type,
            include_seq_neighbors=True,
            n_seq_neighbors=self.n_seq_neighbors,
        )

        assert self.d_2d % d_2d_head_width == 0
        d_2d_num_heads = self.d_2d // d_2d_head_width
        assert self.d_2d == d_2d_num_heads * d_2d_head_width
        assert self.d_2d % 2 == 0

        if self.use_geometric_bias:
            self.proj_geom_2d = nn.Sequential(
                nn.Linear(32 + 6 + 1, self.d_2d, bias=False),  # 32 rbf bases over distance, 6 angles, 1 confidence
                nn.LayerNorm(self.d_2d),
                Linear(self.d_2d, d_2d_num_heads, bias=False, init="normal"),
            )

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
            attention_impl=self.attention_impl,
        )

        self.tri_att_end = TriangleAttention(
            self.d_2d,
            d_2d_head_width,
            d_2d_num_heads,
            inf=1e9,
            starting=False,
            attention_impl=self.attention_impl,
        )

        self.transition_2d = Transition(self.d_2d, 4)

        self.row_drop = AxialDropout(self.dropout * 2, 2)
        self.col_drop = AxialDropout(self.dropout * 2, 1)

        # Notes on initialization:
        # triangle mult/attention final output layer and gate layer (bias=1) weights
        # are properly initialized in the Attention class
        # for transition layer zero out final layer weights
        torch.nn.init.zeros_(self.transition_2d.linear_out.weight)

    def forward(self, mtb_input: MultiTrackBlockInput, src: Tensor | None = None) -> MultiTrackBlockInput:
        z2d = mtb_input.z2d.clone()  # for residual connection
        single_mask = mtb_input.p.bb_mask

        # NOTE this is just for compat
        mask = mtb_input.p.bb_mask.type(z2d.dtype)  # [B, L]
        tri_mask = einops.einsum(single_mask, single_mask, "b i, b j -> b i j").to(z2d.dtype)

        if self.use_geometric_bias:
            assert mtb_input.p is not None, "Need protein data to use geometric bias."
            # NOTE: to prevent information leak if used in InputConditioner
            assert (
                mtb_input.t is not None
            ), "Geometric information should only be used during diffusion to ensure no information leakage."

            global_frames, _ = mtb_input.p.global_frames  # Rigid [B, L, 6, *]
            x_ca = global_frames.t[:, :, 0]  # [B, L, 3]

            if src is None:
                residue_index = mtb_input.p.topology.residue_index  # [B, L]
                chain_index = mtb_input.p.topology.chain_index  # [B, L]
                src, _, _ = self.graph_generator(x_ca, mask, chain_index, residue_index)

            xyz_bb = get_backbone_coords(global_frames.r[:, :, 0], global_frames.t[:, :, 0])  # [B, L, 3, 3]
            confidence = mtb_input.p.bb_mask  # [B, L]
            t2d = bb_xyz_to_t2d(xyz_bb, confidence)  # [B, L, L, 32 + 6 + 1]
            bias = self.proj_geom_2d(t2d)  # [B, L, L, N_heads]

        else:
            if src is None:
                # NOTE: use strictly random graph + seq neighbors for input conditioning to prevent geometric information leakage from mtb_input.p
                residue_index = mtb_input.p.topology.residue_index  # [B, L]
                chain_index = mtb_input.p.topology.chain_index  # [B, L]
                src = _random_graph_w_seq_neighbors(self.S, self.n_seq_neighbors, tri_mask, chain_index, residue_index)
            bias = None

        # Axial attention with triangular bias.
        if "random" in self.graph_type or not self.use_geometric_bias:
            # NOTE: dropout not necessary for random graphs in src
            z2d = z2d + self._checkpoint(self.tri_mul_out, z2d, src=src, single_mask=single_mask)
            z2d = z2d + self._checkpoint(self.tri_mul_in, z2d, src=src, single_mask=single_mask)
            z2d = z2d + self._checkpoint(self.tri_att_start, z2d, src=src, bias=bias, key_padding_mask=single_mask)
            z2d = z2d + self._checkpoint(self.tri_att_end, z2d, src=src, bias=bias, key_padding_mask=single_mask)
        else:
            z2d = z2d + self.row_drop(self._checkpoint(self.tri_mul_out, z2d, src, single_mask=single_mask))
            z2d = z2d + self.row_drop(self._checkpoint(self.tri_mul_in, z2d, src, single_mask=single_mask))
            z2d = z2d + self.row_drop(
                self._checkpoint(self.tri_att_start, z2d, src, bias=bias, key_padding_mask=single_mask)
            )
            z2d = z2d + self.col_drop(
                self._checkpoint(self.tri_att_end, z2d, src, bias=bias, key_padding_mask=single_mask)
            )

        z2d = z2d + self._checkpoint(self.transition_2d, z2d)

        mtb_input.z2d = z2d
        return mtb_input
