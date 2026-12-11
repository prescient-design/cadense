from typing import Dict, Literal, Tuple

import einops
import torch

from ._utils_graphs import compute_r_and_r_vec, compute_r_and_r_vec_linear, gumbel_softmax_topk


class GraphGenerator(torch.nn.Module):
    """Base module for geometric graph generation.

    NOTE: doesn't return separate dst index as "reduction along source dim" pattern is used later
    """

    def __init__(
        self,
        *,
        k: int,  # nearest neighbors to consider if graph_type is knn or knn_plus_random
        S: int,  # total desired number of neighbors
        graph_type: Literal["knn", "random", "knn_plus_random"],
        random_graph_propensity_type: Literal["uniform", "cubic", "exponential"] = "cubic",
        random_graph_propensity_temperature: int = 1.0,
        include_seq_neighbors: bool = False,
        n_seq_neighbors: int = 4,  # number of sequence left-right neighbors to include,
    ) -> None:
        super().__init__()
        self.graph_type = graph_type
        assert S >= k, "total number of edges S should be greater than or equal to k"
        self.S = S
        self.k = k
        if "random" in graph_type:
            assert random_graph_propensity_type in [
                "uniform",
                "cubic",
                "exponential",
            ], f"{random_graph_propensity_type} invalid propensity type"
            self.random_graph_propensity_type = random_graph_propensity_type
            self.temperature = random_graph_propensity_temperature

        self.include_seq_neighbors = include_seq_neighbors
        self.n_seq_neighbors = n_seq_neighbors

    def _rand_graph_propensity(self, r: torch.Tensor, mask_edge: torch.Tensor, src_knn: torch.Tensor = None):
        if self.random_graph_propensity_type == "uniform":
            propensity = torch.ones_like(r)
        elif self.random_graph_propensity_type == "cubic":
            propensity = 1.0 / r**3
        elif self.random_graph_propensity_type == "exponential":
            propensity = torch.exp(-r)
        else:
            raise ValueError

        ibad = mask_edge == 0.0
        propensity.masked_fill_(ibad, 0.0)  # exclusion: set prob of masked residues to zero
        if src_knn is not None:
            propensity.scatter_(2, src_knn, 1e6)  # inclusion: set knn to large number  # todo: check if this worked

        return propensity

    def _prepare_geometry_for_bb_graph(self, x: torch.Tensor, mask: torch.Tensor, large_number: float = 1e6):
        """Compute distances and normalized vectors for bb graph and handle masking.

        Parameters
        ----------
        x: torch.Tensor [B, N, 3]
            frame coordinates, bb (N=L) or global (N=6L)
        mask: torch.Tensor [B, N]
            mask for frame coordinates
        large_number: float, optional
            large number to use for masking, by default 1e6

        Returns
        -------
        torch.Tensor [B, N, N]
            distances
        torch.Tensor [B, N, N, 3]
            normalized vectors
        """
        r, r_vec = compute_r_and_r_vec(x, x)  # [B, N, N], [B, N, N, 3]

        # handle masked residues by setting masked distances to large number
        # as infinities might run into problems
        # we don't care about masking rows as they are not used in message passing later
        mask_index = mask == 0.0  # mask type is float [B, N]
        r.masked_fill_(mask_index[:, None, :], large_number)
        # exclude self-connection from selection
        mask_index = torch.eye(r.size(1), device=r.device).bool()[None]
        r.masked_fill_(mask_index, large_number)
        L = r.size(1)
        mask_edge = mask.unsqueeze(-2).expand(-1, L, -1)  # [B, N, N]
        mask_edge = torch.masked_fill(mask_edge, mask_index, 0.0)

        return r, r_vec, mask_edge

    def _add_seq_neighbors(self, r: torch.Tensor, chain_index: torch.Tensor, residue_index: torch.Tensor):
        # TODO: handling of graphs over gloabl frames
        assert r.shape[:2] == chain_index.shape[:2], "seq neighbors can only be added for bb graph"
        is_same_chain = chain_index[:, None] == chain_index[:, :, None]  # [B, L, L]
        is_near_residue = (
            torch.abs(residue_index[:, None] - residue_index[:, :, None]) <= self.n_seq_neighbors
        )  # [B, L, L]
        is_seq_neighbor = is_same_chain & is_near_residue
        r.masked_fill_(is_seq_neighbor, 1e-6)  # set distance to approx zero (numerically safe) for sequence neighbors
        return r

    def _forward_common(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        chain_index: torch.Tensor = None,
        residue_index: torch.Tensor = None,
        large_number: float = 1e6,
    ):
        r, r_vec, mask_edge = self._prepare_geometry_for_bb_graph(x, mask, large_number)

        k = min(self.k, r.size(-1))
        S = min(self.S, r.size(-1))

        if self.include_seq_neighbors:
            assert (
                chain_index is not None and residue_index is not None
            ), "chain_index and residue_index should be provided for sequence neighbors"
            r = self._add_seq_neighbors(r, chain_index, residue_index)

        if self.graph_type == "knn_plus_random":
            src_knn = torch.topk(r, k, dim=-1, largest=False).indices
            propensity = self._rand_graph_propensity(r, mask_edge, src_knn=src_knn)
            src = gumbel_softmax_topk(propensity, S, self.temperature, dim=-1)
        elif self.graph_type == "random":
            propensity = self._rand_graph_propensity(r, mask_edge, src_knn=None)
            src = gumbel_softmax_topk(propensity, S, self.temperature, dim=-1)
        elif self.graph_type == "fully_connected":
            raise NotImplementedError
        elif self.graph_type == "knn":
            assert self.k == self.S
            src = torch.topk(r, self.k, dim=-1, largest=False).indices
        else:
            raise ValueError

        r = r.gather(-1, src)
        r_vec = r_vec.gather(-2, einops.repeat(src, "... -> ... S", S=3))  # [B, N, S, 3]
        mask_edge = mask_edge.gather(-1, src)  # [B, N, S]

        return src, r, r_vec, mask_edge

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        chain_index: torch.Tensor = None,
        residue_index: torch.Tensor = None,
        large_number: float = 1e6,
    ) -> Tuple[torch.Tensor]:
        """Generate a graph over bb nodes.

        Parameters
        ----------
        x: torch.Tensor [B, N, 3]
            frame coordinates, bb (N=L) or global (N=6L)
        mask_bb: torch.Tensor [B, N]
            mask for frame coordinates
        large_number: float, optional
            large number to use for masking, by default 1e6; infinities might run into problems

        Returns
        -------
        torch.Tensor [B, N, S]
            source index for bb nodes
        torch.Tensor [B, N, S]
            mask for edge for bb nodes
        Dict[str, torch.Tensor]
            geometry [B, N, S, *]
        """
        src, r, r_vec, mask_edge = self._forward_common(
            x, mask, chain_index=chain_index, residue_index=residue_index, large_number=large_number
        )
        geometry = {"r": r, "r_vec": r_vec}

        return src, mask_edge, geometry


class SuperGraphGenerator(GraphGenerator):
    """Module that generates a super graph.

    TODO: refactor to make it more general
    """

    def __init__(
        self,
        k=32,  # nearest neighbors to consider if graph_type is knn or knn_plus_random
        S=64,  # total desired number of neighbors
        graph_type: Literal["knn", "random", "knn_plus_random"] = "knn_plus_random",
        random_graph_propensity_type: Literal["uniform", "cubic", "exponential"] = "cubic",
        random_graph_propensity_temperature=1.0,
        include_seq_neighbors: bool = False,
        n_seq_neighbors: int = 4,  # number of sequence left-right neighbors to include,
    ):
        super().__init__(
            k=k,
            S=S,
            graph_type=graph_type,
            random_graph_propensity_type=random_graph_propensity_type,
            random_graph_propensity_temperature=random_graph_propensity_temperature,
            include_seq_neighbors=include_seq_neighbors,
            n_seq_neighbors=n_seq_neighbors,
        )

    @torch.no_grad()
    def forward(
        self,
        x_bb: torch.Tensor,
        mask_bb: torch.Tensor,
        x_com: torch.Tensor,
        chain_index: torch.Tensor = None,
        residue_index: torch.Tensor = None,
        large_number: float = 1e6,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Generate a super graph.

        Parameters
        ----------
        x_bb: torch.Tensor [B, L, 3]
            bb frame coordinates
        mask_bb: torch.Tensor [B, L]
            mask for bb frame coordinates
        x_com: torch.Tensor [B, L, 3]
            com frame coordinates, in gathered form
        large_number: float, optional
            large number to use for masking, by default 1e6; infinities might run into problems
        chain_index: torch.Tensor, optional
            chain index for each residue, by default None
        residue_index: torch.Tensor, optional
            sequence index for each residue, by default None

        Returns
        -------
        torch.Tensor [B, L, S]
            source index for bb nodes
        torch.Tensor [B, L, S]
            mask for edge for bb nodes
        Dict[str, torch.Tensor]
            geometry for bb nodes
        Dict[str, torch.Tensor]
            geometry for com nodes
        """
        # ---- bb graph ----
        src_bb, r_bb, r_vec_bb, mask_edge_bb = self._forward_common(
            x_bb, mask_bb, chain_index=chain_index, residue_index=residue_index, large_number=large_number
        )

        # compute geometry bb-com
        # no need to return mask for bb-com edges since mask_bb will be used later
        r_bb2com, r_vec_bb2com = compute_r_and_r_vec_linear(x_bb, x_com)  # [B, L], [B, L, 3]
        geometry_com = {"r": r_bb2com, "r_vec": r_vec_bb2com}

        B, L = src_bb.size()[:2]
        # append com node (coupled logic with message passing later)
        # note that f_com is in a gathered form
        src_com = torch.arange(L, 2 * L, 1, device=x_bb.device)  # [L]
        src_com = einops.repeat(src_com, "L -> B L S", B=B, S=1)  # [B, L, 1]
        src_bb = torch.cat([src_bb, src_com], dim=-1)  # [B, L, S+1]
        mask_edge_bb = torch.cat([mask_edge_bb, torch.ones_like(mask_bb).unsqueeze(-1)], dim=-1)  # [B, L, S+1]
        r_bb = torch.cat([r_bb, r_bb2com.unsqueeze(-1)], dim=-1)  # [B, L, S+1]
        r_vec_bb = torch.cat([r_vec_bb, r_vec_bb2com.unsqueeze(-2)], dim=-2)  # [B, L, S+1, 3]
        geometry_bb = {"r": r_bb, "r_vec": r_vec_bb}

        return src_bb, mask_edge_bb, geometry_bb, geometry_com
