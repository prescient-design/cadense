import torch

from .._multitrack_io import MultiTrackBlockInput
from ._base import MultiTrackBlockBase


class IdentityMultiTrackBlock(torch.nn.Module):
    def __init__(self):
        """
        Pass-through block.

        NOTE: mostly for testing purposes.
        """
        super().__init__()

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        return mtb_input

