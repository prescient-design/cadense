import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from ._simple_layers import LinearSteerableTensorsLmax1
from ._steerable_tensors import SteerableTensorsLmax1


class SymmetricContractionLmax1(nn.Module):
    """Symmetric contraction (self-tensor product) module for steerable tensors of order lmax=1. See https://arxiv.org/pdf/2206.07697 (MACE paper) or https://github.com/ACEsuit/mace-jax/tree/main/mace_jax (jax implementation) for more details on the general case.

    Parameters
    ----------
    nc: int
        Number of channels (for scalars and vectors)

    tp_type: str
        Type of tensor product. Either "fc" - fully connected or "dw" - depthwise

    correlation: int
        Correlation / body order
    """

    def __init__(
        self,
        nc: int,
        tp_type: str = ["fc", "dw"],  # "fc" or "dw"
        correlation: int = 3,
    ):
        super().__init__()
        self.nc = nc
        self.correlation = correlation
        self.tp_type = tp_type
        self.nc_intermediate = 4 * self.nc**2 if self.tp_type == "fc" else 4 * nc
        self.linears_for_tp = torch.nn.ModuleList(
            [
                LinearSteerableTensorsLmax1(
                    int(self.nc_intermediate / 2),
                    int(self.nc_intermediate / 2),
                    self.nc,
                    self.nc,
                )
                for _ in range(correlation)
            ]
        )
        # Initialize weights to shape [nc_intermediate, correlation]
        normalization_factor = 1 / np.sqrt(self.nc)
        self.weights = torch.nn.Parameter(
            torch.randn(self.nc_intermediate, correlation) * normalization_factor
        )  # normalize by 1/sqrt(nc)

    def _weighted_fctp(
        self,
        x: SteerableTensorsLmax1,
        y: SteerableTensorsLmax1,
        i: int,
        weights: torch.Tensor,
    ) -> SteerableTensorsLmax1:
        w_ss, w_sv, w_vs, w_vv = rearrange(weights, "q (c m) -> c q m", c=4)

        s_i, v_i = x.s, x.v
        s_j, v_j = y.s, y.v

        # Reshape
        s_i = rearrange(s_i, "i (m) -> i m ()")
        s_j = rearrange(s_j, "j (n) -> j () n")
        v_i = rearrange(v_i, "i k (m) -> i k m ()")
        v_j = rearrange(v_j, "j k (n) -> j k () n")

        # Compute vector-vector, vector-scalar, and scalar-scalar products
        ss = w_ss * rearrange(s_i * s_j, "ij m n -> ij (m n)")
        sv = w_sv.unsqueeze(1) * rearrange(s_i.unsqueeze(-3) * v_j, "ij k m n -> ij k (m n)")
        vs = w_vs.unsqueeze(1) * rearrange(v_i * s_j.unsqueeze(-3), "ij k m n -> ij k (m n)")
        vv = w_vv * rearrange((v_i * v_j).mean(-3), "ij m n -> ij (m n)")

        s_ij = torch.cat([ss, vv], dim=-1)
        v_ij = torch.cat([sv, vs], dim=-1)
        f = SteerableTensorsLmax1(s_ij, v_ij, batch_size=x.batch_size)
        f = self.linears_for_tp[i](f)

        return f

    def _weighted_dwtp(
        self,
        x: SteerableTensorsLmax1,
        y: SteerableTensorsLmax1,
        i: int,
        weights: torch.Tensor,
    ) -> SteerableTensorsLmax1:
        w_ss, w_sv, w_vs, w_vv = rearrange(weights, "q (c m) -> c q m", c=4)

        s_i, v_i = x.s, x.v  # [N, nc], [N, 3, nc]
        s_j, v_j = y.s, y.v

        ss = w_ss * s_i * s_j
        sv = w_sv.unsqueeze(-2) * s_i.unsqueeze(-2) * v_j
        vs = w_vs.unsqueeze(-2) * s_j.unsqueeze(-2) * v_i
        vv = w_vv * (v_i * v_j).mean(-2)
        s = torch.cat([ss, vv], dim=-1)
        v = torch.cat([sv, vs], dim=-1)
        f = SteerableTensorsLmax1(s, v, batch_size=x.batch_size)
        f = self.linears_for_tp[i](f)

        return f

    def forward(self, x: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        """
        Apply the symmetric contraction to the input tensor. Here we make explicitly choose an order for contractions to take place and build them up iteratively. In the MACE paper https://arxiv.org/pdf/2206.07697 Eq.10 there is an extra index eta_nu that considers different ways of contracting many tensors which is symmetrized over in the end. Since we only consider up to lmax = 1, we neglect the effects of this ordering and symmetrization, as it effects higher order contributions more significantly.

        Parameters
        ----------
        x : SteerableTensorsLmax1
            Input tensor

        Returns
        -------
        SteerableTensorsLmax1
            Output tensor

        """
        out = x.clone()
        for order in range(self.correlation):
            weights = self.weights[:, order].repeat(x.batch_size[0], 1)
            if self.tp_type == "fc":
                update = self._weighted_fctp(out, x, order, weights)
            else:
                update = self._weighted_dwtp(out, x, order, weights)

            out = out.add(update)

        return out
