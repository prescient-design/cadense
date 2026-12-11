import torch
from torch import Tensor


def consecutive_starts_and_lengths(input: torch.Tensor) -> tuple[Tensor, Tensor]:
    """Return starting index and length of each contiguous sequence of repeated values in input.

    Parameters
    ----------
    input: Tensor
        Input tensor. Must have `input.ndim == 1`

    Returns
    -------
    output: tuple[Tensor, Tensor]
        Tuple containting `starts` and `lengths`.
    """
    assert input.ndim == 1
    assert isinstance(input, torch.Tensor)
    starts = torch.cat(
        [
            torch.tensor([0], dtype=torch.int64, device=input.device),
            torch.nonzero(torch.ne(input[:-1], input[1:]), as_tuple=True)[0] + 1,
        ]
    )

    lengths = torch.diff(torch.cat([starts, torch.tensor([len(input)], dtype=starts.dtype, device=starts.device)]))

    return starts, lengths
