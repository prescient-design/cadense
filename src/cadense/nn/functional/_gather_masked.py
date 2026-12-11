from torch import Tensor
from torch.masked import MaskedTensor

from cadense.utils import unsqueeze_and_expand


def gather_masked(src: Tensor, index: MaskedTensor, dim: int, **kwargs) -> Tensor:
    """Gather src tensor using masked index.

    Parameters
    ----------
    src
        Source tensor to gather.
    index
        Masked index tensor for gather.
    dim
        Dimension to gather over.
    **kwargs
        Additional arguments to pass to torch.gather.

    Returns
    -------
    Tensor
        Gathered tensor.
    """
    index_unmasked = index.get_data() * index.get_mask()
    g = src.gather(
        dim=dim,
        index=unsqueeze_and_expand(index_unmasked, (*index_unmasked.shape, *src.shape[index_unmasked.ndim :])),
        **kwargs,
    )

    return g
