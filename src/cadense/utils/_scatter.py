import optree
import torch
from torch import Tensor

# vendored from
# https://github.com/rusty1s/pytorch_scatter/blob/master/torch_scatter/composite/softmax.py

USE_PYG_SCATTER = False


def broadcast(src: Tensor, other: Tensor, dim: int):
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    src = src.expand(other.size())
    return src


if USE_PYG_SCATTER:
    from torch_scatter import scatter
else:

    def scatter(src, index, dim, dim_size: int | None = None, reduce="sum"):
        in_shape = src.shape

        if dim < 0:
            dim = src.dim() + dim

        if dim_size is None:
            if index.numel() == 0:
                dim_size = 0
            else:
                dim_size = int(index.max()) + 1

        index = broadcast(index, src, dim)

        assert src.ndim == index.ndim, f"{src.ndim=}, {index.ndim=}"

        out_shape = (*in_shape[:dim], dim_size, *in_shape[dim + 1 :])
        out = torch.zeros(*out_shape, dtype=src.dtype, device=src.device)

        assert out.ndim == index.ndim, f"{out.ndim=}, {index.ndim=} {out_shape=}, {in_shape=}, {dim=}"
        return torch.scatter_reduce(out, dim, index, src, reduce, include_self=False)


def scatter_softmax(src: Tensor, index: Tensor, dim: int = -1, dim_size: int | None = None) -> torch.Tensor:
    if not torch.is_floating_point(src):
        raise ValueError("`scatter_softmax` can only be computed over tensors with floating point data types.")

    index = broadcast(index, src, dim)

    max_value_per_index = scatter(src, index, dim=dim, dim_size=dim_size, reduce="amax")
    max_per_src_element = max_value_per_index.gather(dim, index)

    recentered_scores = src - max_per_src_element
    recentered_scores_exp = recentered_scores.exp_()

    sum_per_index = scatter(recentered_scores_exp, index, dim, dim_size=dim_size, reduce="sum")
    normalizing_constants = sum_per_index.gather(dim, index)

    return recentered_scores_exp.div(normalizing_constants)


def pytree_scatter(pytree, index: Tensor, dim: int = -1, **kwargs):
    def scatter_inner(x: Tensor):
        return scatter(x, index, dim, **kwargs)

    return optree.tree_map(scatter_inner, pytree, namespace="tensordict")
