from typing import Sequence, TypeVar

from torch import Tensor
from torch.masked import MaskedTensor

MaybeMaskedTensor = TypeVar("MaybeMaskedTensor", bound=Tensor | MaskedTensor)


def unsqueeze_and_expand_as(
    tensor_to_expand: MaybeMaskedTensor, tensor_to_expand_as: Tensor | MaskedTensor
) -> MaybeMaskedTensor:
    """Unsqueeze a tensor and expand along the new dimensions to match the shape of the given tensor.

    Examples
    --------
    >>> import torch
    >>> tensor_to_expand = torch.arange(6).reshape(2, 3)
    >>> tensor_to_expand_as = torch.ones(2, 3, 4)

    >>> tensor_to_expand.shape
    torch.Size([2, 3])
    >>> tensor_to_expand
    tensor([[0, 1, 2],
            [3, 4, 5]])

    >>> expanded_tensor = unsqueeze_and_expand_as(tensor_to_expand, tensor_to_expand_as)
    >>> expanded_tensor.shape
    torch.Size([2, 3, 4])
    >>> expanded_tensor[..., 0]
    tensor([[0, 1, 2],
            [3, 4, 5]])
    >>> expanded_tensor[..., 1]
    tensor([[0, 1, 2],
            [3, 4, 5]])
    """
    shape_to_expand_as = tensor_to_expand_as.shape
    return unsqueeze_and_expand(tensor_to_expand, shape_to_expand_as)


def unsqueeze_and_expand(tensor_to_expand: MaybeMaskedTensor, shape_to_expand_as: Sequence[int]) -> MaybeMaskedTensor:
    """Unsqueeze a tensor and expand along the new dimensions to match the given shape.

    Examples
    --------
    >>> import torch
    >>> tensor_to_expand = torch.arange(6).reshape(2, 3)

    >>> tensor_to_expand.shape
    torch.Size([2, 3])
    >>> tensor_to_expand
    tensor([[0, 1, 2],
            [3, 4, 5]])

    >>> expanded_tensor = unsqueeze_and_expand(tensor_to_expand, [2, 3, 4, 5])
    >>> expanded_tensor.shape
    torch.Size([2, 3, 4, 5])
    >>> expanded_tensor[..., 0, 0]
    tensor([[0, 1, 2],
            [3, 4, 5]])
    >>> expanded_tensor[..., 2, 3]
    tensor([[0, 1, 2],
            [3, 4, 5]])
    """
    num_extra_dims = len(shape_to_expand_as) - tensor_to_expand.ndim
    extra_dims = (1,) * num_extra_dims
    unsqueezed_tensor = tensor_to_expand.view(*tensor_to_expand.shape, *extra_dims)

    return unsqueezed_tensor.expand(shape_to_expand_as)


def unsqueeze_for_batched_broadcasting(*tensors: MaybeMaskedTensor) -> tuple[MaybeMaskedTensor, ...]:
    """Unsqueeze tensors with matching batch dimensions so that their shapes support broadcasting.

    Parameters
    ----------
    tensors
        A tuple of tensors whose leading dimensions agree.

    Returns
    -------
        The same tensors with additional 1-long dimensions appended, so that all tensors have the
        same number of dimensions and are broadcastable.

    Examples
    --------
    >>> import torch
    >>> tensor_1 = torch.ones(2, 3)
    >>> tensor_2 = torch.ones(2, 3, 4)

    >>> expanded_tensor_1, expanded_tensor_2 = unsqueeze_for_batched_broadcasting(tensor_1, tensor_2)

    >>> expanded_tensor_1.shape
    torch.Size([2, 3, 1])
    >>> expanded_tensor_2.shape
    torch.Size([2, 3, 4])

    >>> tensor_3 = torch.ones(2, 3, 4, 5)

    >>> expanded_tensor_1, expanded_tensor_2, expanded_tensor_3 = unsqueeze_for_batched_broadcasting(tensor_1, tensor_2, tensor_3)

    >>> expanded_tensor_1.shape
    torch.Size([2, 3, 1, 1])
    >>> expanded_tensor_2.shape
    torch.Size([2, 3, 4, 1])
    >>> expanded_tensor_3.shape
    torch.Size([2, 3, 4, 5])
    """
    desired_ndims = max((tensor.ndim for tensor in tensors))

    return tuple((tensor.view(*tensor.shape, *((1,) * (desired_ndims - tensor.ndim))) for tensor in tensors))


def unsqueeze_like(tensor: Tensor, like: Tensor) -> Tensor:
    """
    Unsqueeze last dimensions of tensor to match another tensor's number of dimensions.

    Parameters
    ----------
    tensor
        Tensor to unsqueeze.
    like
        Tensor whose dimensions to match.

    Returns
    -------
        Unsqueezed tensor.

    Notes
    -----
    Taken from https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting/utils.html#unsqueeze_like
    """
    n_unsqueezes = like.ndim - tensor.ndim
    if n_unsqueezes < 0:
        raise ValueError(f"tensor.ndim={tensor.ndim} > like.ndim={like.ndim}")
    elif n_unsqueezes == 0:
        return tensor
    else:
        return tensor[(...,) + (None,) * n_unsqueezes]


def batched_multiply(left: MaybeMaskedTensor, right: MaybeMaskedTensor) -> MaybeMaskedTensor:
    left, right = unsqueeze_for_batched_broadcasting(left, right)
    return left * right


def batched_add(left: MaybeMaskedTensor, right: MaybeMaskedTensor) -> MaybeMaskedTensor:
    left, right = unsqueeze_for_batched_broadcasting(left, right)
    return left + right
