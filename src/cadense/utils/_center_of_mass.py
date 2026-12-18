from typing import Optional

import einops
import torch
from torch import BoolTensor, Tensor
from torch.masked import MaskedTensor, as_masked_tensor

from ._scatter import scatter
from ._tensor import unsqueeze_and_expand_as


def masked_scatter_sum(tensor, mask, index, dim):
    return scatter(
        tensor * mask[..., None],
        index,
        dim=dim,
        dim_size=tensor.size(dim),
        reduce="sum",
    )


def masked_scatter_mean(tensor, mask, index, dim):
    l, k = tensor.size()[-2:]
    num = masked_scatter_sum(tensor, mask, index, dim)
    # NOTE bool sum scatter is actually AND
    denom = scatter(mask.to(num.dtype), index, dim=dim, dim_size=l, reduce="sum")
    mean = num / denom[..., None]
    # set nan to 0
    mean = torch.where(torch.isnan(mean), torch.zeros_like(mean), mean)

    return mean


def _masked_scatter_mean_gather(tensor, mask, index, dim):
    mean = masked_scatter_mean(tensor, mask, index, dim)
    mean = mean.gather(dim, einops.repeat(index, "... -> ... 3"))
    return mean


def subtract_masked_scatter_mean(tensor, mask, index, dim):
    # placement of torch.no_grad() is important here
    with torch.no_grad():
        mean = _masked_scatter_mean_gather(tensor, mask, index, dim)
    tensor = tensor - mean
    tensor = tensor * mask[..., None]  # zero out masked entries

    return tensor


def project_protein_bbt_to_zero_com(protein, recompute_group_com: bool = False):
    """Project the backbone and group frames of a protein to zero center of mass.

    FIXME: Resolve circular import with `ProteinBBT`.

    Parameters
    ----------
    protein : ProteinBBT
        The protein to project.
    recompute_group_com : bool
        Whether to recompute the group centers of mass based on global bb frame coordinates.
        Useful after slicing, re-definition of the group indices, etc. which would make
        the current group centers of mass invalid.

    Returns
    -------
    ProteinBBT
        The projected protein.
    """
    new_protein = protein.clone()

    # hack to avoid masking issues in functions below

    group_index = protein.topology.group_index

    if recompute_group_com:
        # TODO: refactor this into a separate function?
        bb_mask = protein.bb_mask.type(new_protein.bb_frames.t.dtype)
        # construct global frames
        global_bb_frames_t = new_protein.global_frames[0].t[:, :, 0]  # bb frame
        # compute new com
        new_group_frames_t = _masked_scatter_mean_gather(global_bb_frames_t, bb_mask, group_index, dim=1)
        # new bb frames

        # TODO test with non-trivial group rotations
        new_protein.bb_frames.set("t", global_bb_frames_t - new_group_frames_t)
        new_protein.group_frames.set("t", new_group_frames_t)

    new_bb_frames = new_protein.bb_frames
    projected_bb_translations = grouped_zero_com_projection(new_bb_frames.t, group_index, bb_mask=new_protein.bb_mask)
    new_bb_frames.set("t", projected_bb_translations)

    new_group_frames_dense, new_group_frames_dense_mask = new_protein.get_group_frames_dense()
    projected_group_translations_dense = project_to_zero_com(new_group_frames_dense.t, mask=new_group_frames_dense_mask)
    new_group_frames_dense.set("t", projected_group_translations_dense)
    new_protein.set_group_frames_dense(new_group_frames_dense)

    return new_protein


def scattered_zero_com_projection(
    x: Tensor | MaskedTensor, group_index: Tensor | MaskedTensor, *, dim: int = 1
) -> Tensor:
    """Project to zero center of mass for data which is repeated multiple times across the indices in `group_index`.

    We operate on data which consists of `N = group_index.max() + 1` distinct data points but is
    repeated multiple times in the expanded `[B, L, ...]` representation. We map to the compact
    `[B, N, ...]` representation, subtract the center of mass, and map back to the expanded
    `[B, L, ...]` representation.

    Parameters
    ----------
    dim: int
        Can only be 0, 1, or 2 currently

    TODO: Properly document and tidy this, and handle masking more properly (i.e. we should
    probably be returning a `MaskedTensor` here if either `x` or `group_index` are masked).

    FIXME: this uses incorrect mask (i.e. group_index.get_mask()) for the mean computation, which should
    be replaced with bb_mask.
    """
    if dim > 2:
        # temporay fix until we no longer require python3.10
        raise ValueError("dim must be 0, 1, or 2")

    if isinstance(group_index, MaskedTensor):
        group_index_mask = group_index.get_mask()
        unmasked_group_index = group_index.get_data() * group_index_mask
        dummy_index = unmasked_group_index.max() + 1
        unmasked_group_index[~group_index_mask] = dummy_index

        result_with_dummies = scatter(x, unmasked_group_index, reduce="max", dim=dim)
        mask_with_dummies = scatter(group_index_mask.int(), unmasked_group_index, reduce="max", dim=dim).bool()

        # TO DO: once python3.10 is no longer required, revert to Jae's version using tuple unpacking
        # result = result_with_dummies[*(slice(None),) * dim, :dummy_index, ...]  # type: ignore
        # mask = mask_with_dummies[*(slice(None),) * dim, :dummy_index, ...]  # type: ignore

        slice_off_dummy_indices = (slice(None),) * dim + (slice(0, dummy_index),)
        result = result_with_dummies[slice_off_dummy_indices]  # type: ignore
        mask = mask_with_dummies[slice_off_dummy_indices]  # type: ignore
        mask = unsqueeze_and_expand_as(mask, result)

        projected_result = project_to_zero_com(as_masked_tensor(result, mask), dim)  # type: ignore

        unmasked_group_index[~group_index_mask] = 0
        gather_group_index = unmasked_group_index.unsqueeze(-1).expand(*unmasked_group_index.shape, 3)

        return projected_result.get_data().gather(dim, gather_group_index)
    else:
        result = scatter(x, group_index, reduce="max", dim=dim)
        projected_result = project_to_zero_com(result, dim)
        gather_group_index = unsqueeze_and_expand_as(group_index, projected_result)

        return projected_result.gather(dim, gather_group_index)


def grouped_zero_com_projection(
    x: Tensor, group_index: Tensor, *, bb_mask: Optional[BoolTensor] = None, dim: int = 1
) -> Tensor:
    """Project the centers of mass to zero for a batch of grouped 3D coordinates.

    In normal usage we expect the input tensors to be of shape `[B, L, 3]` and `[B, L]`, and we
    aggregate along the `L` dimension. Each `[L, 3]`-shaped slice of `x` contains coordinates for
    a single batch element. The corresponding `[L]`-shaped slice of `group_index` contains indices
    assigning each element to a group. In the output tensor, the `x` coordinates within each group
    are translated so that each group within each batch element has zero center of mass.

    TODO: This is partially redundant with `cadense.nn.functional.weighted_scatter_mean`, and
    we should figure out how best to consolidate these functions.

    FIXME: this uses incorrect mask (i.e. group_index.get_mask()) for the mean computation, which should
    be replaced with bb_mask.

    Parameters
    ----------
    x
        The input tensor, of shape `[*S, L, D]`.
    group_index
        The group index `Tensor` or `MaskedTensor`, of shape `[*S, L]`.
    bb_mask
        Mask of shape `[*S, L]`.
    dim
        The dimension along which to compute the mean.

    Returns
    -------
    The projected tensor, with zero center of mass within each group. Shape `[*S, D]`.
    """
    assert not isinstance(group_index, MaskedTensor), f"{group_index=}"

    if bb_mask is not None:
        # don't mutate original group index
        group_index = group_index.clone()

        # mask by scattering masked elements to dummy index
        dummy_index = group_index.max() + 1
        group_index[~bb_mask] = dummy_index

    mean = scatter(x, group_index, dim=dim, reduce="mean")
    mean = mean.gather(dim=1, index=unsqueeze_and_expand_as(group_index, x))

    return x - mean


def project_to_zero_com(input: Tensor, dim: int = 1, mask: Optional[BoolTensor] = None) -> Tensor:
    """Project the input tensor to have a center of mass at zero along a specified dimension.

    Parameters
    ----------
    input
        The input tensor to be adjusted.
    dim, optional
        The dimension along which to compute the center of mass, by default 1.
    mask, optional
        A boolean mask tensor of the same shape as `input`. Elements corresponding to `False` in the mask
        are ignored when computing the center of mass. The center of mass of the full output tensor, including
        elements which are masked out, is not guaranteed to be zero. The center of mass is only zero across
        the unmasked elements along the specified dimension.

    Returns
    -------
        A tensor with the same shape as `input`, where the center of mass along the specified dimension
        is shifted to zero.
    """
    if mask is not None:
        masked_input = input.clone()
        masked_input[~mask] = torch.nan
        return input - masked_input.nanmean(dim=dim, keepdim=True)
    else:
        return input - input.mean(dim=dim, keepdim=True)
