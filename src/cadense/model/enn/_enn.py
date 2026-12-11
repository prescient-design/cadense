from typing import Callable

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from cadense.model._multitrack_io import MultiTrackBlockInput

from .._multitrack_blocks import MultiTrackBlockBase
from ._mlp import MLP


class ENNBlock(MultiTrackBlockBase):
    """endomorphic block for e3nn message passing."""

    def __init__(
        self,
        global_frames_embedding: Callable[..., torch.nn.Module],
        sc2bb: Callable[..., torch.nn.Module],
        mix_f_bb: Callable[..., torch.nn.Module],
        com_supernodes_embedding: Callable[..., torch.nn.Module],
        enn_layer_bb: Callable[..., torch.nn.Module],  # e3nn layer for bb update
        enn_layer_com: Callable[..., torch.nn.Module],  # e3nn layer for com update
        num_layers: int,
        super_graph_generator: Callable[..., torch.nn.Module],
        use_act_checkpoint: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.enn_layers_bb = nn.ModuleList(
            [enn_layer_bb(d_2d=self.d_2d, d_3d=self.d_3d) for _ in range(self.num_layers)]
        )
        self.enn_layers_com = nn.ModuleList([enn_layer_com(d_2d=0, d_3d=self.d_3d) for _ in range(self.num_layers)])
        # NOTE we pass d_2d=0 because com layers do not receive the 2d embeddings

        self.global_frames_embedding = global_frames_embedding(nc_scalar=self.d_3d, nc_vector=self.d_3d, d_1d=self.d_1d)
        self.sc2bb = sc2bb(d_2d=self.d_2d, d_3d=self.d_3d)
        self.mix_f_bb = mix_f_bb(nc_s=self.d_3d, nc_v=self.d_3d)
        self.com_supernodes_embedding = com_supernodes_embedding(nc_s=self.d_3d, nc_v=self.d_3d)
        self.super_graph_generator = super_graph_generator()
        self.bb_com_edge_embedding = nn.Parameter(torch.randn(self.d_2d))
        self.bb_com_embedding_mixer = MLP(self.d_2d + 1, self.d_2d, 2, self.d_2d)
        self.use_act_checkpoint = use_act_checkpoint

    def forward(self, mt: MultiTrackBlockInput) -> MultiTrackBlockInput:
        """Forward pass of the ENN block.

        Parameters
        ----------
        mt: MultiTrackBlockInput
            Shape [B, L, *]

        Returns
        -------
        MultiTrackBlockInput
            Shape [B, L, *]
        """
        # access all relevant inputs used below for clarity
        z1d = mt.z1d
        z2d = mt.z2d
        f_bb_prev = mt.f_bb
        pt = mt.p
        t = mt.t
        residue_type_logits = F.one_hot(pt.residue_type, num_classes=21)  # logits [B, L, 21]
        group_frames = pt.group_frames  # Rigid [B, L]
        group_index = pt.topology.group_index  # [B, L]
        residue_index = pt.topology.residue_index  # [B, L]
        chain_index = pt.topology.chain_index  # [B, L]
        global_frames, global_frames_mask = pt.global_frames  # Rigid [B, L, 6, *], [B, L, 6]
        B, L = global_frames.batch_size[:2]
        global_frames = global_frames.reshape(B, 6 * L)
        global_frames_mask = global_frames_mask.reshape(B, 6 * L).type(z1d.dtype)

        # get global tensor embeddings [B, 6L, *]
        f_global = self.global_frames_embedding(global_frames.r, residue_type_logits, z1d)

        # perform knn e3nn message passing to all residue bb/sc frame features to just bb frames
        # could be just 1-layer message aggregation
        f_bb, x_bb, mask_bb = self._checkpoint(
            self.sc2bb, f_global, global_frames.t, global_frames_mask
        )  # [B, L, *], [B, L, 3]

        # mix in previous bb embedding
        if f_bb_prev is not None:
            f_bb = self.mix_f_bb(f_bb, f_bb_prev)
        else:
            # this avoids missing gradients for mix_f_bb in first layer
            # TODO put 3d embeddings together with other multitrack embedding modules
            f_bb = self.mix_f_bb(f_bb, f_global[:, ::6])

        # precompute super graph & geometry used in message passing
        # note here we consider fixed graph for all layers
        # makes sense to keep inside ENNBlock geometry might change across blocks
        x_com = group_frames.t
        src_bb, mask_edge_bb, geometry_bb, geometry_com = self.super_graph_generator(
            x_bb, mask_bb, x_com, chain_index, residue_index
        )

        # embed com supernodes
        f_com = self.com_supernodes_embedding(group_index)

        # collate 2d embedding edges (+ bb-CoM edge embedding) for message passing to bb nodes
        z2d_collated = self._collate_2d(z2d, src_bb, t)  # [B, L, S, d_2d]

        # update bb and com nodes in an alternating fashion
        for ilayer in range(self.num_layers):
            # update com nodes
            f_com = self._checkpoint(
                self.enn_layers_com[ilayer], f_com, f_bb, mask_bb, geometry_com, None, group_index, None
            )

            # update bb nodes
            f_src = torch.cat([f_bb, f_com], dim=1)  # cat([B, L, *], [B, L, *], dim=1) --> [B, 2 * L, *]
            f_bb = self._checkpoint(
                self.enn_layers_bb[ilayer], f_bb, f_src, mask_edge_bb, geometry_bb, src_bb, None, z2d_collated
            )

        mt = MultiTrackBlockInput(
            z0d=mt.z0d,
            z1d=mt.z1d,
            z2d=mt.z2d,
            f_bb=f_bb,
            f_com=f_com,
            p=mt.p,
            t=mt.t,
            batch_size=mt.batch_size,
        )

        return mt

    def _checkpoint(self, module: nn.Module, *args) -> nn.Module:
        if self.use_act_checkpoint:
            return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True)
        else:
            return module(*args)

    def _collate_2d(self, z2d: torch.Tensor, src: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Collate 2d embeddings for message passing to bb nodes.

        Parameters
        ----------
        z2d: torch.Tensor
            Shape [B, L, L, d_2d]
        src: torch.Tensor
            Shape [B, L, S]
            last index in last dimension is the index of the CoM node
        t: torch.Tensor
            Shape [B]
        """
        B, L, L, d_2d = z2d.size()
        src = src[..., :-1]  # remove CoM node index [B, L, S-1]
        z2d_collated = z2d.gather(2, src.unsqueeze(-1).expand(-1, -1, -1, d_2d))  # [B, L, S-1, d_2d]
        com_edge = self.bb_com_edge_embedding.unsqueeze(0).expand(B, -1)  # [B, d_2d]
        bb_com_edge = self.bb_com_embedding_mixer(torch.cat([com_edge, t.unsqueeze(-1)], dim=-1))
        bb_com_edge = bb_com_edge.unsqueeze(1).expand(-1, L, -1).unsqueeze(2)  # [B, L, 1, d_2d]
        z2d_collated = torch.cat([z2d_collated, bb_com_edge], dim=2)  # [B, L, S, d_2d]

        return z2d_collated
