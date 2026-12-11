from typing import Union

import torch
from tensordict import tensorclass


@tensorclass
class SteerableTensors:
    """base class for steerable tensors."""

    def get_features(self, l: int) -> torch.Tensor:
        """Get features of a specific degree l.

        Returns
        -------
        torch.Tensor
            features of degree l
        """
        raise NotImplementedError


@tensorclass
class SteerableTensorsLmax1(SteerableTensors):
    """SteerableTensors with upto l_max=1 features.

    use channel last convention
    """

    s: torch.Tensor  # scalar features [..., nc_s]
    v: torch.Tensor  # vector features [..., 3, nc_v]

    def get_features(self, l: int) -> torch.Tensor:
        if l == 0:
            return self.s
        elif l == 1:
            return self.v
        else:
            raise ValueError

    def add(self, other: "SteerableTensorsLmax1") -> "SteerableTensorsLmax1":
        return SteerableTensorsLmax1(s=self.s + other.s, v=self.v + other.v, batch_size=self.batch_size)

    def gather(self, src: Union[torch.Tensor, None]) -> "SteerableTensorsLmax1":
        """Perform gather operation on steerable tensors.

        todo: separate function?

        currently implemented only for two scenarios

        jhl: this might be a bottleneck for large tensors
        """
        if src is None:
            # no gather
            return self
        elif len(src.size()) == 3:
            # the integer range of src is [0, L)
            B, L, k = src.size()
            nc_s = self.s.size(-1)
            nc_v = self.v.size(-1)

            # linear complexity gather
            src = src.reshape(B, L * k)  # [B, L * k]
            s = self.s.gather(1, src.unsqueeze(-1).expand(-1, -1, nc_s))  # [B, L * k, nc_s]
            s = s.reshape(B, L, k, nc_s)  # [B, L, k, nc_s]
            v = self.v.gather(1, src[..., None, None].expand(-1, -1, 3, nc_v))  # [B, L * k, 3, nc_v]
            v = v.reshape(B, L, k, 3, nc_v)  # [B, L, k, 3, nc_v]

            return SteerableTensorsLmax1(s=s, v=v, batch_size=(B, L, k))
        else:
            raise ValueError("src should be None or have shape (B, L, k)")

    def expand_as(self, other: "SteerableTensorsLmax1") -> "SteerableTensorsLmax1":
        """Perform expand_as operation on steerable tensors.

        todo: separate function?

        limited use cases for now. coupled logic and not general.
        used for expanding destination tensor to match source tensor
        """
        if len(other.s.size()) == len(self.s.size()):
            return self
        elif len(other.s.size()) > len(self.s.size()):
            # assume dim 2 is the one to expand
            B_, L_ = self.s.size()[:2]
            B, L = other.s.size()[:2]
            assert B_ == B and L_ == L
            k = other.s.size(2)
            s = self.s.unsqueeze(2).expand(-1, -1, k, -1)
            v = self.v.unsqueeze(2).expand(-1, -1, k, -1, -1)
            assert s.size() == other.s.size() and v.size() == other.v.size()
            return SteerableTensorsLmax1(s=s, v=v, batch_size=(B, L, k))
        else:
            raise NotImplementedError("only implemented for certain size tensors")

    def rotate(self, r: torch.Tensor) -> "SteerableTensorsLmax1":
        """Rotate the steerable tensors by rotation matrices.

        Parameters
        ----------
        r: torch.Tensor [..., 3, 3]
            rotation matrices, one for each node

        Returns
        -------
        SteerableTensorsLmax1
            rotated steerable tensors
        """
        assert r.size()[:-2] == self.batch_size
        # rotate vector features
        v = torch.einsum("... i j, ... j c -> ... i c", r, self.v)

        return SteerableTensorsLmax1(s=self.s, v=v, batch_size=self.batch_size)
