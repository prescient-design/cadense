import torch
import torch.nn as nn


class AxialDropout(nn.Module):
    """Implementation of dropout with the ability to share the dropout mask along a particular dimension."""

    def __init__(self, rate: float, batch_dim: int | list[int]):
        super(AxialDropout, self).__init__()

        self.rate = rate
        if isinstance(batch_dim, int):
            batch_dim = [batch_dim]
        self.batch_dim = batch_dim
        self.dropout = nn.Dropout(self.rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape)
        if self.batch_dim is not None:
            for bd in self.batch_dim:
                shape[bd] = 1
        return x * self.dropout(x.new_ones(shape))
