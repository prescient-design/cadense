from abc import ABC, abstractmethod
from typing import Generic, Protocol, TypeVar

import torch
from torch import Tensor

from cadense.utils import (
    unsqueeze_and_expand_as,
)


class LieAlgebraElementProtocol(Protocol):
    def __neg__(self: "LieAlgebraElement") -> "LieAlgebraElement":
        ...

    def __add__(self: "LieAlgebraElement", other: "LieAlgebraElement") -> "LieAlgebraElement":
        ...

    def __sub__(self: "LieAlgebraElement", other: "LieAlgebraElement") -> "LieAlgebraElement":
        ...

    def __mul__(self: "LieAlgebraElement", other: "Tensor | Coefficient | float") -> "LieAlgebraElement":
        ...

    def __rmul__(self: "LieAlgebraElement", other: "Tensor | Coefficient | float") -> "LieAlgebraElement":
        ...


class CoefficientProtocol(Protocol):
    def __mul__(self: "Coefficient", other: "Tensor | Coefficient | float") -> "Coefficient":
        ...

    def __rmul__(self: "Coefficient", other: "Tensor | Coefficient | float") -> "Coefficient":
        ...

    def __pow__(self: "Coefficient", other) -> "Coefficient":
        ...


LieAlgebraElement = TypeVar("LieAlgebraElement", bound=LieAlgebraElementProtocol)
GroupElement = TypeVar("GroupElement")
Coefficient = TypeVar("Coefficient", bound=CoefficientProtocol)


class Dynamics(ABC, torch.nn.Module, Generic[GroupElement, LieAlgebraElement, Coefficient]):
    """Represents an SDE on a Lie Group.

    For a Lie group `G` with Lie algebra `A`, this class exposes the drift coefficient `f` and
    diffusion coefficient `g` of an SDE

        dx = f(x) dt + g dW ,

    along with the drift and diffusion coefficients for the corresponding reverse-time SDE

        dx = [-f(x) + 0.5 (1 + α²) g² ∇log(p(x))] dt + α g dW ,

    and the score,

        ∇log(p_t(x_t | x_0)) .

    Note that all variables in the above expressions depend on `t` - we mostly leave this implicit
    for compactness of notation.

    This class also exposes methods for sampling from:
        1. Brownian motion on the Lie group `G`. This corresponds to sampling a small increment δW
           in the Lie algebra `A`.
        2. The conditional distribution `p_t(x_t | x_0)` under the SDE.

    Notes
    -----
    We use the convention that time 0 corresponds to data and time 1 corresponds to noise, so that
    the process of adding noise to the data occurs forwards in time.

    In the above reverse SDE, `α_t` may be chosen freely. Each choice results in a different
    reverse SDE, but all of these SDEs have the same marginals at each time step. We leave the
    choice of `α_t` up to the calling code.

    Expected batch shape is `[B, M]` where `M` is either the max number of residues or max number of groups,
    which is inferred from relevant ModelingTask attributes. This implementation detail is left
    for child classes to handle. In addition, `keep_fixed` ModelingTask attributes do not modify the SDE
    (i.e., drift, diffusion, reverse drift, reverse diffusion, and the form of score) but instead are used
    to modify the outputs of noising and sampling related functions directly in the child classes.

    Inherits from torch.nn.Module to allow for easy parameter management (e.g. device placement, etc.).
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

    @abstractmethod
    def set_modeling_task(self, *args, **kwargs) -> None:
        """Set modeling task parameters used to specify the full SDE such as noise levels, keep_fixed, etc."""

    @abstractmethod
    def diffusion(self, t: Tensor, **kwargs) -> Coefficient:
        """Diffusion coefficient of the forward SDE.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` diffusion coefficients.
        """

    @abstractmethod
    def drift(
        self,
        time_t_features: GroupElement,
        t: Tensor,
        **kwargs,
    ) -> LieAlgebraElement:
        """Drift coefficient of the forward SDE.

        Parameters
        ----------
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` drift coefficients.
        """

    @abstractmethod
    def score(
        self,
        time_0_features: GroupElement,
        time_t_features: GroupElement,
        t: Tensor,
        **kwargs,
    ) -> LieAlgebraElement:
        """Score of the conditional distribution at time `t`.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` scores.
        """

    @abstractmethod
    def sample_noise(self, std: Coefficient, **kwargs) -> LieAlgebraElement:
        """Sample noise for Brownian motion on the Lie group.

        Parameters
        ----------
        std
            A batch of `[B, M, ...]` standard deviations.

        Returns
        -------
            A batch of `[B, M, ...]` samples from the Lie algebra.
        """

    @abstractmethod
    def sample_conditional(
        self,
        time_0_features: GroupElement,
        t: Tensor,
        **kwargs,
    ) -> GroupElement:
        """Sample a Lie group element from the conditional distribution `p_t(x_t | x_0)`.

        Parameters
        ----------
        time_0_features
            A batch of `[B, M]` group elements representing feature values at time 0.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` group elements at time `t`.
        """

    @abstractmethod
    def expected_score_norm(self, t: Tensor, **kwargs) -> Coefficient:
        """Compute expected norm of the score at time `t`.

        Parameters
        ----------
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` expected norms.
        """

    def reverse_diffusion(
        self,
        alpha_t: Tensor | float,
        t: Tensor,
        **kwargs,
    ) -> Coefficient:
        """Diffusion coefficient of the reverse SDE.

        Parameters
        ----------
        alpha_t
            Free parameter defining which member of the family of reverse SDEs we're using.
            Tensor of shape `[B,]`, or a float.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` diffusion coefficients.
        """
        return self.diffusion(t, **kwargs) * alpha_t

    def reverse_drift(
        self,
        time_t_features: GroupElement,
        time_t_score: LieAlgebraElement,
        alpha_t: Tensor | float,
        t: Tensor,
        **kwargs,
    ) -> LieAlgebraElement:
        """Drift coefficient of the reverse SDE.

        Parameters
        ----------
        time_t_features
            A batch of `[B, M]` group elements representing feature values at time `t`.
        time_t_score
            A batch of `[B, M]` estimates of the conditional score at time `t`, `∇log(p_t(x_t | x_0))`.
            We assume that this score has been modified appropriately (e.g., CoM projection, zero-out masking
            according to `keep_fixed`, etc.) so no further modification is needed here.
        alpha_t
            Free parameter defining which member of the family of reverse SDEs we're using.
            Tensor of shape `[B,]`, or a float.
        t
            Time between 0 and 1. Tensor of shape `[B,]`.

        Returns
        -------
            A batch of `[B, M]` drift coefficients.
        """
        return (
            -self.drift(time_t_features, t, **kwargs)
            + 0.5 * (1 + alpha_t**2) * (self.diffusion(t, **kwargs) ** 2) * time_t_score
        )

    def _apply_keep_fixed_mask(self, tensor: Tensor) -> Tensor:
        """Apply keep_fixed mask to the input tensor.

        keep_fixed is a boolean tensor of shape [B, M] where True indicates that the corresponding
        dofs should be kept fixed.
        """
        if self.keep_fixed is not None:
            assert self.keep_fixed.get_data().dtype == torch.bool
            return tensor * unsqueeze_and_expand_as((~self.keep_fixed.get_data()).type(tensor.dtype), tensor)
        return tensor
