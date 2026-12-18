import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(torch.nn.Module):
    """MLP with variable number of layers."""

    def __init__(self, nc_in, nc_out, num_layers, nc_hidden, nonlinearity=F.relu, add_layer_norm=True):
        super().__init__()
        self.num_layers = num_layers
        assert num_layers >= 2
        self.nc_in = nc_in
        self.nc_out = nc_out
        self.nc_hidden = nc_hidden
        self.linears = torch.nn.ModuleList(
            [nn.Linear(nc_in, nc_hidden)]
            + [nn.Linear(nc_hidden, nc_hidden) for _ in range(num_layers - 2)]
            + [nn.Linear(nc_hidden, nc_out)]
        )
        self.nonlinearity = nonlinearity
        self.add_layer_norm = add_layer_norm
        if self.add_layer_norm:
            self.layer_norms = torch.nn.ModuleList(
                [nn.LayerNorm(nc_in)] + [nn.LayerNorm(nc_hidden) for _ in range(num_layers - 1)]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_layers):
            if self.add_layer_norm:
                x = self.layer_norms[i](x)
            x = self.linears[i](x)
            if i < self.num_layers - 1:  # do not apply nonlinearity on the last layer
                x = self.nonlinearity(x)

        return x
