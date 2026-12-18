# https://github.com/gcorso/DiffDock/blob/main/utils/geometry.py
import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

# Where we need to divide by some possibly-small value, we clamp the minimum absolute value to this
# level to avoid division by zero.
_EPSILON = 1e-8


def riemannian_gradient(f: Callable, matrix: torch.Tensor) -> torch.Tensor:
    """Compute the Riemannian gradient of a function `f` on SO(3) at the group element represented by `matrix`.

    Parameters
    ----------
    f
        Function from SO(3) to R^n.
    matrix
        SO(3) group element, represented as a 3x3 matrix (or a batch thereof).

    Returns
    -------
    Riemannian gradient of f at groupelem. Note that the output is in the angle-axis representation
    of the Lie algebra.
    """
    coefficients = torch.zeros(
        list(matrix.shape[:-2]) + [3],
        requires_grad=True,
        dtype=matrix.dtype,
        device=matrix.device,
    )
    exp_algebra = axis_angle_to_matrix(coefficients)
    shifted_groupelem = torch.einsum("...ij,...jk->...ik", exp_algebra, matrix)
    grad_coefficients = torch.autograd.grad(f(shifted_groupelem).sum(), coefficients)[0]
    return grad_coefficients


def standardize_axis_angle(axis_angle: torch.Tensor) -> torch.Tensor:
    """Ensure that the norm of the angle-axis vector lies in the range [0, pi].

    Adapted from framediff
    https://github.com/jasonkyuyim/se3_diffusion/blob/master/data/so3_utils.py#L141C1-L176C61

    Parameters
    ----------
        angleaxis (torch.Tensor): Angle-axis representation of SO(3) Lie algebra element.

    Returns
    -------
        torch.Tensor: Standardized angle-axis representation of the input Lie algebra element.
    """
    theta = torch.linalg.norm(axis_angle, axis=-1)
    k = torch.floor(theta / 2.0 / torch.pi)

    # Ensure that angle is in [0;2pi).
    angle = theta - 2 * k * torch.pi

    # Avoids dividing by 0.
    theta_eps = torch.where(torch.isclose(theta, torch.zeros_like(theta), atol=_EPSILON, rtol=0), 1.0, theta)

    # Shift angle to be in [0, pi].
    normalized_angle = torch.where(angle <= torch.pi, angle, 2 * torch.pi - angle)
    norm_ratio = torch.where(torch.isclose(theta, torch.zeros_like(theta)), 1.0, normalized_angle / theta_eps)

    # Reverse sign if angle was greater than pi.
    norm_ratio = torch.where(angle > torch.pi, -norm_ratio, norm_ratio)
    return torch.einsum("...,...i->...i", norm_ratio, axis_angle)


def quaternion_to_matrix(quaternions):
    """Convert rotations given as quaternions to rotation matrices.

    From https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html

    Parameters
    ----------
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns
    -------
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def axis_angle_to_quaternion(axis_angle):
    """Convert rotations given as axis/angle to quaternions.

    From https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html

    Parameters
    ----------
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns
    -------
        quaternions with real part first, as tensor of shape (..., 4).
    """
    eps = 1e-6
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    angles = angles.clamp(
        max=math.pi - eps
    )  ### clamping maintains numerical invertibility r = exp(log(v)), v = log(exp(r))
    half_angles = 0.5 * angles
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    quaternions = torch.cat([torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1)
    return quaternions


def axis_angle_to_matrix(axis_angle):
    """Convert rotations given as axis/angle to rotation matrices.

    From https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html

    Parameters
    ----------
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns
    -------
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as rotation matrices to axis/angle.

    Parameters
    ----------
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns
    -------
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """Return torch.sqrt(torch.max(0, x)) but with a zero subgradient where x is 0."""
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as rotation matrices to quaternions.

    Parameters
    ----------
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns
    -------
        quaternions with real part first, as tensor of shape (..., 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is small,
    # the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)

    return quat_candidates[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))


def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as quaternions to axis/angle.

    Parameters
    ----------
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns
    -------
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    axisangle = quaternions[..., 1:] / sin_half_angles_over_angles
    return standardize_axis_angle(axisangle)


def geodesic_distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Compute the geodesic distance between two SO(3) group elements.

    Parameters
    ----------
    left
        First SO(3) group element, represented as a 3x3 matrix (or a batch thereof).
    right
        Second SO(3) group element, represented as a 3x3 matrix (or a batch thereof).

    Returns
    -------
    Geodesic distance between the two input group elements.
    """
    angle = matrix_to_axis_angle(left.transpose(-1, -2) @ right).norm(dim=-1)
    return angle.abs() * 0.5 ** (1 / 2)


def quaternion_mean(quaternions: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""Compute chordal mean of quaternions.

    The output quaternion \bar{q} minimizes the loss function:

        L(\bar{q}) = \sum_{i=1}^{N} w_i ||R(\bar{q}) - R(q_i)||_F^2

    where R(q) is the rotation matrix corresponding to the quaternion q.

    Parameters
    ----------
    quaternions: torch.Tensor
        Input quaternions, shape [...,N,4]
    weights: Optional[torch.Tensor] = None
        Relative importance of the rotations, shape [...,N]

    Returns
    -------
    output: torch.Tensor
        Mean quaternions, shape [...]

    References
    ----------
        1. Scipy implementation, https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.mean.html
        2. Hartley, Richard, et al., “Rotation Averaging”, International Journal of Computer Vision 103, 2013, pp. 267-305.
           https://doi.org/10.1007/s11263-012-0601-0
    """
    if quaternions.shape[-1] != 4:
        raise ValueError(f"{quaternions.shape=} does not have trailing dimension 4")

    if weights is None:
        weights = torch.ones(*quaternions.shape[:-1])

    if weights.shape != quaternions.shape[:-1]:
        raise ValueError(f"{weights.shape=} != {quaternions.shape[:-1]=}")

    K = torch.einsum("...mi,...mj->...ij", weights[..., None] * quaternions, quaternions)
    _, v = torch.linalg.eigh(K)

    return v[..., :, -1]


def center_angle(angle, prefactor=2.0):
    """Center torsion angle to be in a proper support."""
    offset = prefactor * math.pi / 2.0
    return (angle + offset) % (prefactor * math.pi) - offset


def wrapped_normal_unnormalized_log_density(omega, sigma, N=10, prefactor=2.0):
    """Return the unnormalized log density of wrapped normal distribution at omega with standard deviation sigma.

    Parameters
    ----------
    omega: torch.Tensor
        Shape (N,)
        angles in radian [0, pi]
    sigma: torch.Tensor
        Shape (N,)
        standard deviation of wrapped normal distribution
    N: int
        number of integer to sum
    prefactor: float
        2.0 for 2 * pi periodicity

    Returns
    -------
    log_unnormalized_pdf : torch.Tensor
        Shape (N,)
    """
    omega = omega.reshape(-1, 1)
    sigma = sigma.reshape(-1, 1)
    Ns = torch.arange(-N, N + 1, 1, dtype=omega.dtype, device=omega.device).reshape(1, -1)
    args = -((omega + prefactor * math.pi * Ns) ** 2) / (2 * sigma**2)
    log_unnormalized_pdf = torch.logsumexp(args, dim=-1)

    return log_unnormalized_pdf


def get_safe_angle_from_axis_angle(axis_angle):
    if axis_angle.dtype is torch.float64:
        eps = 1e-22
    else:
        eps = 1e-12

    angle = (axis_angle.square().sum(dim=1) + eps).sqrt()

    return angle


def wrap_angle_of_axis_angle(angle):
    # wrap angles
    too_big = angle >= math.pi
    sgn = torch.ones_like(angle)
    sgn[too_big] = -1
    angle[too_big] = 2 * math.pi - angle[too_big]

    return angle, sgn


def wrap_axis_angle(axis_angle: torch.Tensor) -> torch.Tensor:
    """Wrap the angle of an axis-angle representation to [0, pi).

    More numerically stable than standardize_axis_angle.

    TODO: merge with standardize_axis_angle.

    Parameters
    ----------
    axis_angle
        Axis-angle representation of SO(3) Lie algebra element.
        Shape: (..., 3).

    Returns
    -------
    Wrapped axis-angle representation of the input Lie algebra element.
    """
    angle, axis = split_axis_angle(axis_angle)

    return angle.unsqueeze(-1) * axis


def split_axis_angle(axis_angle: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split the angle and axis of an axis-angle representation.

    Wraps the angle to [0, pi) and normalizes the axis.

    Parameters
    ----------
    axis_angle
        Axis-angle representation of SO(3) Lie algebra element.
        Shape: (..., 3).

    Returns
    -------
    angle
        Angle of the input axis-angle representation.
        Shape: (...,).
    axis
        Axis of the input axis-angle representation.
        Shape: (..., 3).
    """
    assert axis_angle.shape[-1] == 3, "Input must be axis-angle representation."
    batch_size = axis_angle.shape[:-1]
    axis_angle = axis_angle.view(-1, 3)

    # zero score for small angles
    angle = get_safe_angle_from_axis_angle(axis_angle)
    axis = axis_angle / angle[:, None]  # unit vector
    angle = angle % (2 * math.pi)  # wrap to [0, 2pi). previously missing.
    angle, sgn = wrap_angle_of_axis_angle(angle)
    axis = sgn.unsqueeze(-1) * axis

    # restore original shape
    axis = axis.view(*batch_size, 3)
    angle = angle.view(*batch_size)

    return angle, axis


def unit_quaternion_to_matrix(u):
    norm = (1 + u.square().sum(dim=-1)).sqrt()
    b, c, d = (u / norm[..., None]).unbind(dim=-1)
    a = 1 / norm
    quat = torch.stack([a, b, c, d], dim=-1)
    mat = quaternion_to_matrix(quat)
    return mat
