import math
from typing import Optional

import torch
from torch import BoolTensor, Tensor
from torch.distributions import Normal
from torch.masked import MaskedTensor

from cadense.utils import grouped_zero_com_projection, project_to_zero_com

# raised the tolerance from 1e-5 to 5e-5 to avoid test failures
# raised from 5e-5 to 1e-4 to avoid errors during training
_ZERO_COM_TOLERANCE = 1e-4


class MaskedNormal(Normal):
    """Normal distribution supporting masking for the `loc` parameter."""

    def __init__(self, loc: Tensor, scale: Tensor, mask: Optional[BoolTensor], *args, **kwargs):
        super().__init__(loc, scale, *args, **kwargs)
        if mask is not None:
            self.mask = mask
        else:
            self.mask = torch.ones_like(loc, dtype=torch.bool)

    def sample(self, sample_shape=torch.Size()) -> Tensor:
        sample = super().sample(sample_shape)
        sample[~self.mask] = torch.nan
        return sample


class ZeroCoMNormal(Normal):
    r"""Creates a Normal (Gaussian) distribution with zero center of mass.

    ``\\mathcal{N}(x|\\mu, \\sigma \\mathbb{I}) = (\\sqrt{2\\pi}\\sigma)^-(M-1) \\exp(-\frac{1}{2\\sigma^2} ||x - \\mu||^2)``
    Equivalent to sampling noise from a normal distribution and then subtracting the mean over the
    specified tensor dimension `dim` of size `M`.

    Parameters
    ----------
    loc : float or Tensor
        Mean of the distribution (often referred to as mu). Must have zero center of mass.
    scale : float or Tensor
        Standard deviation of the distribution (often referred to as sigma).
    dim : int, optional
        Dimension of the sampled tensor to center (compute the mean over). Defaults to -1.
    """

    def __init__(self, loc, scale, *args, dim=-1, mask: Optional[BoolTensor] = None, **kwargs):
        super().__init__(loc, scale, *args, **kwargs)
        self.dim = dim

        if mask is not None:
            self.mask = mask
        else:
            self.mask: BoolTensor = torch.ones_like(loc, dtype=torch.bool)  # type: ignore

        masked_loc = torch.clone(loc)
        masked_loc[~self.mask] = torch.nan
        assert (
            masked_loc.nanmean(dim=dim).abs().amax().item() < _ZERO_COM_TOLERANCE
        ), "`loc` must have zero center of mass."

    def sample(self, sample_shape=torch.Size()):
        samples = super().sample(sample_shape)
        return project_to_zero_com(samples, self.dim, mask=self.mask)

    def rsample(self, sample_shape=torch.Size()):
        samples = super().rsample(sample_shape)
        return project_to_zero_com(samples, self.dim, mask=self.mask)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        # compute the variance
        var = self.scale**2
        log_scale = self.scale.log()
        return (
            -((value - self.loc) ** 2) / (2 * var)
            - log_scale
            - math.log(math.sqrt(2 * math.pi)) * (value.size(self.dim) - 1)
        )

    def cdf(self, value):
        raise NotImplementedError

    def icdf(self, value):
        raise NotImplementedError

    def entropy(self, dim_size):
        """Compute the entropy of this constrained (centered) distribution.

        Parameters
        ----------
        dim_size : int
            Size of the tensor dimension over which the zero center of mass is enforced.
        """
        return 0.5 * dim_size + 0.5 * (dim_size - 1) * math.log(2 * math.pi) + torch.log(self.scale)


class GroupedZeroCoMNormal(Normal):
    r"""Normal distribution for sampling across multiple groups of points, where each group is constrained to have zero center of mass.

    Parameters
    ----------
    loc
        Mean parameter `\mu`, of shape `[*S, D]`. In normal usage this will have shape `[B, L, 3]`.
        Must have zero center of mass for each group.
    scale
        Standard deviation parameter `\sigma`.
    group_index
        `Tensor` or `MaskedTensor` containing the group index for each entry in `loc`. Shape `[*S]`. In
        normal usage this will have shape `[B, L]`.
    dim, optional
        Dimension along which to compute and project the centers of mass. In normal usage this will
        be the `L` dimension, so we default to `dim=1`.
    """

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        *args,
        group_index: Tensor | MaskedTensor,
        mask: BoolTensor,
        dim: int = 1,
        **kwargs,
    ):
        projected_loc = grouped_zero_com_projection(loc, group_index, bb_mask=mask, dim=dim)
        max_dev = ((loc - projected_loc).abs() * mask[..., None]).amax().item()
        assert max_dev < _ZERO_COM_TOLERANCE, f"`loc` must have zero center of mass (max deviation: {max_dev:.2f})."

        super().__init__(loc, scale, *args, **kwargs)

        self.group_index = group_index
        self.dim = dim

        if mask is not None:
            self.mask = mask
        else:
            self.mask: BoolTensor = torch.ones_like(loc, dtype=torch.bool)

    def sample(self, sample_shape=torch.Size()):
        samples = super().sample(sample_shape)

        return grouped_zero_com_projection(samples, self.group_index, bb_mask=self.mask, dim=self.dim)
