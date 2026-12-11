from typing import List, Optional

from torch import nn
from torch.utils.checkpoint import checkpoint

from ._multitrack_io import MultiTrackBlockInput


class MultiTrackSequential(nn.Module):
    """A sequential block of endomorphic MultiTrack blocks.

    An endomorphic block is a layer that takes in the same input and output.
    This is useful for creating a sequence of layers that operate on the same
    input and output. Note we take in factory functions as args.

    TODO: add support for configuring interactions between tracks and turning
    off certain tracks.

    Example:
        es = MultiTrackSequential(EndomorphicBlock1, EndomorphicBlock2, EndomorphicBlock3)
        z0d, z1d, z2d, f_bb_prev, f_com_prev = es(p, z0d, z1d, z2d, f_bb_prev, f_com_prev)
    """

    def __init__(self, *blocks, apply_ckpts: Optional[List[bool]] = None, **kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([block(**kwargs) for block in blocks])
        if apply_ckpts is None:
            apply_ckpts = [False] * len(self.blocks)
        else:
            assert len(apply_ckpts) == len(self.blocks), "length of apply_ckpts must equal number of multitrack blocks"
        self.apply_ckpts = apply_ckpts

    @classmethod
    def from_mapping(cls, blocks, apply_ckpts=None, **kwargs):
        return cls(*blocks.values(), apply_ckpts=apply_ckpts, **kwargs)

    def _checkpoint(self, module: nn.Module, apply_ckpt: bool, *args, **kwargs) -> nn.Module:
        if apply_ckpt:
            # TODO: rng state handling; set to True for now for blocks with stochastic layers (e.g., dropout)
            return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        else:
            return module(*args, **kwargs)

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        for app_ckpt, block in zip(self.apply_ckpts, self.blocks):
            mtb_input = self._checkpoint(block, app_ckpt, mtb_input)

        return mtb_input
