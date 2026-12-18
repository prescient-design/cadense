import torch
from tensordict import tensorclass

from cadense import ProteinBBT


@tensorclass
class MultiTrackBlockInput:
    """
    Input and output to a MultiTrackBlock.

    Batch size should be [B] since different tracks can have different dims.

    Attributes
    ----------
    z0d : torch.Tensor  [B, d0]
        0D features
    z1d : torch.Tensor  [B, L, d1]
        1D features, sequence embeddings.
    z2d : torch.Tensor  [B, L, L, d2]
        2D features, residue pair embeddings.
    f_bb : torch.Tensor
        Backbone features
    f_com : torch.Tensor
        Center of mass features
    p : ProteinBBTLogit
        Protein backbone torsion logit
    t : torch.Tensor  [B]
        Time for dynamics.
    """

    z0d: torch.Tensor
    z1d: torch.Tensor
    z2d: torch.Tensor
    f_bb: torch.Tensor
    f_com: torch.Tensor
    p: ProteinBBT
    t: torch.Tensor

    def __post_init__(self):
        assert len(self.batch_size) == 1, "Batch size should be [B]"

    def detach(self):
        return MultiTrackBlockInput(
            z0d=self.z0d.detach() if self.z0d is not None else None,
            z1d=self.z1d.detach() if self.z1d is not None else None,
            z2d=self.z2d.detach() if self.z2d is not None else None,
            f_bb=self.f_bb.detach() if self.f_bb is not None else None,
            f_com=self.f_com.detach() if self.f_com is not None else None,
            p=self.p,  # assume no grad flow
            t=self.t,  # assume no grad flow
            batch_size=self.batch_size,
        )

    def requires_grad_(self, requires_grad: bool = True):
        for key in self.keys():
            x = getattr(self, key)
            if type(x) is torch.Tensor:
                setattr(self, key, x.requires_grad_(requires_grad))
        return self
