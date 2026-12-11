from numbers import Number
from typing import Optional

import optree
import torch
from e3nn import o3
from tensordict import tensorclass

from cadense.nn.functional import identity_matrix, kabsch
from cadense.utils import batched_add, batched_multiply, tensorclass_register_optree_node


@tensorclass_register_optree_node
@tensorclass
class Rigid:
    t: torch.Tensor  # [...,3]
    r: torch.Tensor  # [...,3,3]

    def __post_init__(self):
        assert isinstance(self.t, torch.Tensor)
        assert isinstance(self.r, torch.Tensor)
        assert self.t.shape[-1] == 3
        assert self.r.shape[-2:] == (3, 3)
        assert self.t.shape[:-1] == self.r.shape[:-2]

    def compose(self, other):
        r = torch.einsum("...ij,...jk->...ik", self.r, other.r)
        t = self.t + torch.einsum("...ij,...j->...i", self.r, other.t)
        return Rigid(t, r, batch_size=r.shape[:-2])

    def __call__(self, x: torch.Tensor):
        return self.t + torch.einsum("...ij,...j->...i", self.r, x)

    def inverse(self):
        return Rigid(
            -torch.einsum("...ji,...j->...i", self.r, self.t), self.r.transpose(-2, -1), batch_size=self.batch_size
        )

    @classmethod
    def zeros(cls, *shape, dtype=None, layout=torch.strided, device=None, requires_grad=False):
        t = torch.zeros(*(*shape, 3), dtype=dtype, layout=layout, device=device, requires_grad=requires_grad)
        r = torch.zeros(*(*shape, 3, 3), dtype=dtype, layout=layout, device=device, requires_grad=requires_grad)
        return cls(t, r, batch_size=(*shape,))

    @classmethod
    def identity(cls, *size, dtype=None, layout=torch.strided, device=None, requires_grad=False):
        t = torch.zeros(*(*size, 3), dtype=dtype, layout=layout, device=device, requires_grad=requires_grad)
        r = identity_matrix(3, size)
        return cls(t, r, batch_size=(*size,))

    @classmethod
    def rand(cls, *shape, dtype=None, layout=torch.strided, device=None, requires_grad=False):
        t = torch.randn((*shape, 3), dtype=dtype, layout=layout, device=device, requires_grad=requires_grad)
        r = o3.rand_matrix(*shape, dtype=dtype, device=device, requires_grad=requires_grad)
        return cls(t, r, batch_size=(*shape,))

    @classmethod
    def kabsch(
        cls, x: torch.Tensor, y: torch.Tensor, *, weights: Optional[torch.Tensor] = None, driver: Optional[str] = None
    ):
        """Compute the optimal rigid transformation between two paired sets of points.

        See cadense.nn.functional.kabsch

        Examples
        --------
        >>> B, N, D = (11, 4, 3)
        >>> T = Rigid.rand(B)
        >>> x = torch.randn(B,N,D)
        >>> y = T.unsqueeze(-1)(x)
        >>> T_kabsch = Rigid.kabsch(y, x)
        >>> torch.testing.assert_close(T_kabsch.t, T.t)
        >>> torch.testing.assert_close(T_kabsch.r, T.r)

        In this example we see that the kabsch algorithm successfully recovers the exact
        translation/rotation describing the transformation between x_ref and y.
        """
        t, r = kabsch(x, y, weights=weights, driver=driver)
        return cls(t, r, batch_size=x.shape[:-2])


@tensorclass_register_optree_node
@tensorclass
class RigidTangent:
    """An element of the Lie algebra of SE(3)."""

    t: torch.Tensor  # [..., 3]
    r: torch.Tensor  # [..., 3]

    def __post_init__(self):
        assert isinstance(self.t, torch.Tensor)
        assert isinstance(self.r, torch.Tensor)
        assert self.t.shape[-1] == 3
        assert self.r.shape[-1] == 3
        assert self.t.shape == self.r.shape

    def __neg__(self) -> "RigidTangent":
        return optree.tree_map(lambda x: -x, self, namespace="tensordict")  # type: ignore

    def __add__(self, other: "RigidTangent") -> "RigidTangent":
        return optree.tree_map(lambda x, y: x + y, self, other, namespace="tensordict")  # type: ignore

    def __sub__(self, other: "RigidTangent") -> "RigidTangent":
        return optree.tree_map(lambda x, y: x - y, self, other, namespace="tensordict")  # type: ignore

    def __pow__(self, other: Number) -> "RigidTangent":
        """Elementwise power of the tensors in the `RigidTangent` object.

        Useful for loss functions that require the square of the tangent vectors.
        """
        return optree.tree_map(lambda x: x**other, self, namespace="tensordict")

    def __mul__(self, other: "torch.Tensor | RigidTangentCoefficient | Number") -> "RigidTangent":
        if isinstance(other, torch.Tensor):
            return self._tensor_mul(other)
        elif isinstance(other, RigidTangentCoefficient):
            return self._coefficient_mul(other)
        elif isinstance(other, Number):
            return self._scalar_mul(other)
        else:
            return NotImplemented

    def __rmul__(self, other: "torch.Tensor | RigidTangentCoefficient") -> "RigidTangent":
        return self * other

    def _tensor_mul(self, other: torch.Tensor) -> "RigidTangent":
        def multiply_by_other(x):
            return batched_multiply(x, other)

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore

    def _coefficient_mul(self, other: "RigidTangentCoefficient") -> "RigidTangent":
        assert other.t.shape == self.batch_size[: other.t.ndim]
        assert other.r.shape == self.batch_size[: other.r.ndim]

        return RigidTangent(
            t=batched_multiply(other.t, self.t),
            r=batched_multiply(other.r, self.r),
            batch_size=self.batch_size,
        )  # type: ignore

    def _coefficient_add(self, other: "RigidTangentCoefficient") -> "RigidTangent":
        assert other.t.shape == self.batch_size[: other.t.ndim]
        assert other.r.shape == self.batch_size[: other.r.ndim]

        return RigidTangent(
            t=batched_add(other.t, self.t),
            r=batched_add(other.r, self.r),
            batch_size=self.batch_size,
        )  # type: ignore

    def _scalar_mul(self, other: Number) -> "RigidTangent":
        def multiply_by_other(x):
            return x * other

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore


@tensorclass_register_optree_node
@tensorclass
class RigidTangentCoefficient:
    """Holds collections of scalars that we can use to scale a `RigidTangent`.

    Given the following objects:
        - `tangent`: A `RigidTangent` of batch size `[B, L]`;
        - `residue_coefficient`: A `RigidTangentCoefficient` of batch size `[B, L]`;
        - `batch_coefficient`: A `RigidTangentCoefficient` of batch size `[B]`;
        - `residue_tensor`: A `Tensor` of shape `[B, L]`;
        - `batch_tensor`: A `Tensor` of shape `[B]`;

    we support the following elementwise multiplications:
        - `X_coefficient * tangent` -> `RigidTangent`;
        - `X_tensor * tangent` -> `RigidTangent`;
        - `X_coefficient * X_coefficient` -> `RigidTangentCoefficient`;
        - `residue_tensor * residue_coefficient` -> `RigidTangentCoefficient`;
        - `batch_tensor * X_coefficient` -> `RigidTangentCoefficient`;
    """

    t: torch.Tensor
    r: torch.Tensor

    def __post_init__(self):
        assert isinstance(self.t, torch.Tensor)
        assert isinstance(self.r, torch.Tensor)
        assert self.t.shape == self.r.shape == self.batch_size

    def __pow__(self, other: Number) -> "RigidTangentCoefficient":
        return RigidTangentCoefficient(
            t=self.t**other,
            r=self.r**other,
            batch_size=self.batch_size,
        )  # type: ignore

    def __mul__(self, other: "torch.Tensor | RigidTangentCoefficient | Number") -> "RigidTangentCoefficient":
        if isinstance(other, torch.Tensor):
            return self._tensor_mul(other)
        elif isinstance(other, RigidTangentCoefficient):
            return self._coefficient_mul(other)
        elif isinstance(other, Number):
            return self._scalar_mul(other)
        else:
            return NotImplemented

    def __rmul__(self, other: "torch.Tensor | RigidTangentCoefficient") -> "RigidTangentCoefficient":
        return self * other

    def _tensor_mul(self, other: torch.Tensor) -> "RigidTangentCoefficient":
        def multiply_by_other(x):
            return batched_multiply(x, other)

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore

    def _coefficient_mul(self, other: "RigidTangentCoefficient") -> "RigidTangentCoefficient":
        assert other.t.shape == self.batch_size
        assert other.r.shape == self.batch_size

        return optree.tree_map(batched_multiply, self, other, namespace="tensordict")  # type: ignore

    def _scalar_mul(self, other: Number) -> "RigidTangentCoefficient":
        def multiply_by_other(x):
            return x * other

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore
