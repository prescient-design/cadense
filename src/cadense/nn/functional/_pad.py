import functools
from typing import Any

import torch
from tensordict import TensorDict, is_tensorclass

# TODO fill values???


@functools.singledispatch
def pad_end(input: torch.Tensor, pad_len: int, dim: int = 0) -> torch.Tensor:
    pad = [0] * 2 * input.ndim
    pad[-(2 * dim + 1)] = pad_len
    return torch.nn.functional.pad(input, pad)


@pad_end.register
def _(input: torch.masked.MaskedTensor, pad_len: int, dim: int = 0) -> torch.masked.MaskedTensor:
    return torch.masked.masked_tensor(pad_end(input.get_data(), pad_len, dim), pad_end(input.get_mask(), pad_len, dim))


# TODO is this best way to provide generic implementation for tensorclasses?
@functools.singledispatch
def pad_to_target_length(input: Any, target_length: int, dim: int = 0) -> Any:
    if is_tensorclass(input):
        assert dim < input.ndim
        batch_size = list(input.batch_size)
        batch_size[dim] = target_length
        return input.apply(
            lambda x: pad_to_target_length(x, target_length=target_length, dim=dim), batch_size=batch_size
        )
    raise NotImplementedError()


@pad_to_target_length.register
def _(input: torch.Tensor, target_length: int, dim: int = 0) -> torch.Tensor:
    """Pad dimension `dim` to length `target_length`."""
    pad_len = target_length - input.shape[dim]
    assert pad_len >= 0, f"{pad_len=}"
    if pad_len == 0:
        # Note: strange behavior if input is not cloned but just returned as is
        return input.clone()
    else:
        return pad_end(input, pad_len, dim)


@pad_to_target_length.register
def _(input: TensorDict, target_length: int, dim: int = 0) -> TensorDict:
    assert dim < input.ndim, f"{dim=}, {input.ndim=}"
    batch_size = list(input.batch_size)
    batch_size[dim] = target_length
    return input.apply(lambda x: pad_to_target_length(x, target_length=target_length, dim=dim), batch_size=batch_size)


def pad_sequence(input: list[torch.Tensor], target_length: int, dim: int = 1) -> torch.Tensor:
    """Pad dimension `dim` of inputs to length `target_length` and cat on dim 0."""
    return torch.cat([pad_to_target_length(x, target_length=target_length, dim=dim) for x in input], dim=0)
