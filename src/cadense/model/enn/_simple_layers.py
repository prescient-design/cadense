import torch
import torch.nn as nn

from ._steerable_tensors import SteerableTensorsLmax1


class LayerNormLmax1(torch.nn.Module):
    def __init__(self, nc_s: int, nc_v: int):
        super().__init__()
        """implement layernorm in the equiformer"""
        self.nc_s = nc_s
        self.nc_v = nc_v
        self.gamma_s = torch.nn.Parameter(torch.ones(self.nc_s))
        self.beta_s = torch.nn.Parameter(torch.zeros(self.nc_s))
        self.gamma_v = torch.nn.Parameter(torch.ones(self.nc_v))

    def forward(self, f: SteerableTensorsLmax1, eps: float = 1e-6) -> SteerableTensorsLmax1:
        """Forward pass.

        Parameters
        ----------
        f: SteerableTensorsLmax1 [*, nc_s], [*, 3, nc_v]
            steerable tensors
        eps: float, optional
            epsilon, by default 1e-6

        Returns
        -------
        SteerableTensorsLmax1 [*, nc_s], [*, 3, nc_v]
            steerable tensors
        """
        # -- scalar
        s = f.s  # [*, nc_s]
        mu = s.mean(dim=-1, keepdim=True)  # [*, 1]
        s = s - mu  # [*, nc_s]
        square_norm_s = s.square()  # [*, nc_s]
        rms = (square_norm_s.mean(dim=-1, keepdim=True) + eps).sqrt()  # [*, 1]
        s = self.gamma_s.expand_as(s) * s / rms + self.beta_s.expand_as(s)

        # -- vector
        v = f.v
        square_norm_v = v.square().mean(dim=-2, keepdim=True)  # [B, L, 1, nc_v]
        rms = (square_norm_v.mean(dim=-1, keepdim=True) + eps).sqrt()  # [B, L, 1, nc_v]
        v = self.gamma_v.expand_as(v) * v / rms

        return SteerableTensorsLmax1(s, v, batch_size=f.batch_size)


class LinearSteerableTensorsLmax1(torch.nn.Module):
    """module that performs linear transformation on steerable tensors."""

    def __init__(
        self,
        nc_s_in: int,
        nc_v_in: int,
        nc_s_out: int,
        nc_v_out: int,
        bias_scalar=False,
        zero_init=False,
    ):
        super().__init__()
        self.nc_s_in = nc_s_in
        self.nc_v_in = nc_v_in
        self.nc_s_out = nc_s_out
        self.nc_v_out = nc_v_out
        self.bias_scalar = bias_scalar
        self.linear_s = nn.Linear(nc_s_in, nc_s_out, bias=bias_scalar)
        self.linear_v = nn.Linear(nc_v_in, nc_v_out, bias=False)

        if zero_init:
            nn.init.zeros_(self.linear_s.weight)
            if bias_scalar:
                nn.init.zeros_(self.linear_s.bias)
            nn.init.zeros_(self.linear_v.weight)

    def forward(self, f: SteerableTensorsLmax1) -> SteerableTensorsLmax1:
        s = self.linear_s(f.get_features(l=0))
        v = self.linear_v(f.get_features(l=1))

        return SteerableTensorsLmax1(s, v, batch_size=f.batch_size)
