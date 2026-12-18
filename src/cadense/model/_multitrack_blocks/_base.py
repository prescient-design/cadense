import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class MultiTrackBlockBase(torch.nn.Module):
    """Base class for multitrack blocks holding common config options."""

    def __init__(self, *, d_1d: int, d_2d: int, d_3d: int, dropout: float, use_act_checkpoint: bool = False):
        super().__init__()
        self.d_1d = d_1d
        self.d_2d = d_2d
        self.d_3d = d_3d
        self.dropout = dropout
        self.use_act_checkpoint = use_act_checkpoint

    def _checkpoint(self, module: nn.Module, *args, **kwargs) -> nn.Module:
        if self.use_act_checkpoint:
            return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
        else:
            return module(*args, **kwargs)
