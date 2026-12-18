from typing import Callable, Tuple

import torch

from cadense.utils import GraphGenerator

from ._mlp import MLP
from ._simple_layers import LayerNormLmax1, LinearSteerableTensorsLmax1
from ._steerable_tensors import SteerableTensorsLmax1
from ._utils import get_xavier_initialized_tensor


class GlobalFramesEmbeddingLmax1(torch.nn.Module):
    """module that provides global frames tensor embedding."""

    def __init__(
        self,
        nc_scalar,
        nc_vector,
        basis_size,
        d_logit: int = 21,
        d_1d: int = 32,
    ):
        super().__init__()
        self.nc_scalar = nc_scalar
        self.nc_vector = nc_vector
        self.basis_size = basis_size
        self.dim = d_logit
        self.d_1d = d_1d

        # define basis; one per frame
        w_s = get_xavier_initialized_tensor((6, self.basis_size, self.nc_scalar), gain=1)
        self.w_s = torch.nn.Parameter(w_s)
        b_s = torch.zeros((6, nc_scalar))
        self.b_s = torch.nn.Parameter(b_s)

        w_v = get_xavier_initialized_tensor((6, self.basis_size, 3, self.nc_vector))
        self.w_v = torch.nn.Parameter(w_v)

        # define MLP
        dim_in = d_logit + d_1d
        dim_out = 2 * 6 * self.basis_size
        self.mlp = MLP(dim_in, dim_out, 2, dim_out)

    def forward(self, r: torch.Tensor, logits: torch.Tensor, z1d: torch.Tensor) -> SteerableTensorsLmax1:
        """Given rotation matrices, logits, and 1d embeddings, return steerable tensors.

        Parameters
        ----------
        r: torch.Tensor [B, 6L, 3, 3]
            rotation matrices
        logits: torch.Tensor [B, L, 21]
            logit vectors
        z1d: torch.Tensor [B, L, d_1d]
            1d embedding

        Returns
        -------
        SteerableTensorsLmax1 [B, 6L, *]
            steerable tensors
        """
        B, L, _ = logits.size()
        feats = torch.cat([logits, z1d], dim=-1)  # [B, L, d_logit + d_z1d]

        q = self.mlp(feats).reshape(B, L, 2, 6, self.basis_size)
        q_s, q_v = torch.unbind(q, dim=2)  # [B, L, 6, basis_size]
        # b:batch;l=residue;f=frames;s=basis;c=channels
        s = torch.einsum("b l f s, f s c -> b l f c", q_s, self.w_s) + self.b_s[None, None]  # [B, L, 6, nc_scalar]
        v = torch.einsum("b l f s, f s k c -> b l f k c", q_v, self.w_v)  # [B, L, 6, 3, nc_vector]

        # reshape to expected
        s = s.reshape(B, 6 * L, self.nc_scalar)
        v = v.reshape(B, 6 * L, 3, self.nc_vector)

        # rotate to global frame
        v = torch.einsum("b l i j, b l j k -> b l i k", r, v)  # [B, 6L, 3, nc_vector]

        return SteerableTensorsLmax1(s, v, batch_size=[B, 6 * L])


class MixSteerableTensorsLmax1(torch.nn.Module):
    def __init__(
        self,
        nc_s: int,
        nc_v: int,
    ):
        """Mix in previous tensor embeddings.

        Parameters
        ----------
        nc_s: int
            number of scalar features
        nc_v: int
            number of vector features
        """
        super().__init__()
        self.nc_s = nc_s
        self.nc_v = nc_v
        # note: we might want to mix only old scalars, as high degree tensors from previous iteration might be oriented the "wrong way"
        self.layer_norm = LayerNormLmax1(nc_s, nc_v)
        self.linear = LinearSteerableTensorsLmax1(nc_s, nc_v, nc_s, nc_v, bias_scalar=True)

    def forward(self, f_bb: SteerableTensorsLmax1, f_bb_prev: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        f_bb_update = self.linear(self.layer_norm(f_bb_prev))

        return f_bb.add(f_bb_update)


class Sc2BBLmax1(torch.nn.Module):
    def __init__(
        self,
        enn_layer: Callable[..., torch.nn.Module],
        num_layers: int,  # number of layers
        k: int,  # number of neighbors
        d_2d: int,  # dimension of 2d edge embeddings
        d_3d: int,  # number of scalar/vector channels
    ):
        """Perform knn e3nn message passing to all residue bb/sc frame features to just bb frames.

        JHL: in the future, we might want to consider a more general message passing module that incorporates
        other inputs like sequence index, chain index, etc.
        """
        super().__init__()
        self.num_layers = num_layers
        self.d_2d = d_2d
        self.d_3d = d_3d
        assert num_layers > 0
        # NOTE we pass d_2d=0 because enn_layer does not receive 2d embeddings here
        self.enn_layers = torch.nn.ModuleList([enn_layer(d_2d=0, d_3d=self.d_3d) for _ in range(self.num_layers)])
        self.knn_graph_generator = GraphGenerator(k=k, S=k, graph_type="knn")

    def forward(
        self,
        f_global: SteerableTensorsLmax1,
        x_global: torch.Tensor,
        mask_global: torch.Tensor,
    ) -> Tuple[SteerableTensorsLmax1, torch.Tensor, torch.Tensor]:
        """
        Rely on "magic number" of six frames per residue to determine final layer message passing.

        Parameters
        ----------
        f_global: SteerableTensorsLmax1 [B, 6L, *]
            steerable tensors
        x_global: torch.Tensor [B, 6L, 3]
            global frame coordinates
        mask_global: torch.Tensor [B, 6L]
            mask for global frames

        Returns
        -------
        SteerableTensorsLmax1 [B, L, *]
            steerable tensors
        torch.Tensor [B, L, 3]
            bb frame coordinates
        torch.Tensor [B, L]
            mask for bb frames
        """
        src, mask_edge, geometry = self.knn_graph_generator(x_global, mask_global)  # [B, 6L, k], [B, 6L, k, *]

        # todo: make last layer message passing to bb frames more efficient
        for ilayer in range(self.num_layers - 1):
            f_global = self.enn_layers[ilayer](f_global, f_global, mask_edge, geometry, src, None, None)

        # final layer: subset nodes update to bb frames
        geometry = {k: v[:, ::6] for k, v in geometry.items()}  # subset to bb frames for dst nodes
        src = src[:, ::6]
        mask_edge = mask_edge[:, ::6]
        f_dst = f_global[:, ::6]
        f_bb = self.enn_layers[self.num_layers - 1](f_dst, f_global, mask_edge, geometry, src, None, None)

        # subset nodes update to bb frames
        x_bb = x_global[:, ::6]
        mask_bb = mask_global[:, ::6]

        return f_bb, x_bb, mask_bb


class ComSupernodesEmbeddingLmax1(torch.nn.Module):
    def __init__(
        self,
        nc_s: int,
        nc_v: int,
        max_num_groups: int = 3,
    ):
        """Embed com supernodes based on group index.

        note that only scalar embeddings are non-zero to preserve equivariance
        """
        super().__init__()
        self.nc_s = nc_s
        self.nc_v = nc_v
        self.max_num_groups = max_num_groups
        self.scalar_embedding = torch.nn.Embedding(max_num_groups + 1, nc_s)

    def forward(self, group_index: torch.Tensor) -> SteerableTensorsLmax1:
        """Generate com supernodes based on group index.

        Parameters
        ----------
        group_index: torch.Tensor [B, L]
            group index of residues

        Returns
        -------
        SteerableTensorsLmax1 [B, L, nc_s], [B, L, 3, nc_v]
            steerable tensors for nodes
        """
        s = self.scalar_embedding(group_index)
        v = torch.zeros(tuple(group_index.size()) + (3, self.nc_v), device=group_index.device)  # [B, L, 3, nc_v]

        return SteerableTensorsLmax1(s, v, batch_size=group_index.size())
