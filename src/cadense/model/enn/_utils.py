from typing import List

import torch
import torch.nn as nn


def get_xavier_initialized_tensor(shape: List[int], gain=1.0) -> torch.Tensor:
    """
    Return a tensor with Xavier initialization.

    Parameters
    ----------
    shape: List[int]
        The shape of the tensor.

    Returns
    -------
    torch.Tensor
        The tensor with Xavier initialization.
    """
    w = torch.empty(shape)
    nn.init.xavier_uniform_(w, gain=gain)

    return w
