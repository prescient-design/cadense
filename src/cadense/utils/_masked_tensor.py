from typing import TypeVar

import torch
from torch import Tensor
from torch.masked import MaskedTensor

MaybeMaskedTensor = TypeVar("MaybeMaskedTensor", bound=Tensor | MaskedTensor)


def masked_zeros_like(maybe_masked_tensor: MaybeMaskedTensor) -> MaybeMaskedTensor:
    if isinstance(maybe_masked_tensor, MaskedTensor):
        data = maybe_masked_tensor.get_data()
        assert isinstance(data, Tensor)
        return MaskedTensor(data=torch.zeros_like(data), mask=maybe_masked_tensor.get_mask())  # type: ignore
    else:
        return torch.zeros_like(maybe_masked_tensor)
