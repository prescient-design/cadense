import functools

import torch


@functools.singledispatch
def coordinates_to_dihedral(input: torch.Tensor) -> torch.Tensor:
    """Compute dihedral angle from a set of four points.

    Given an input tensor with shape (*, 4, 3) representing points (p1, p2, p3, p4)
    compute the dihedral angle between the plane defined by (p1, p2, p3) and (p2, p3, p4).

    Parameters
    ----------
    input: torch.Tensor
        Shape (*, 4, 3)

    Returns
    -------
    torsion: torch.Tensor
        Shape (*,)
    """
    assert input.ndim >= 3
    assert input.shape[-2] == 4
    assert input.shape[-1] == 3

    # difference vectors: [a = p2 - p1, b = p3 - p2, c = p4 - p3]
    delta = input[..., 1:, :] - input[..., :-1, :]
    a, b, c = torch.unbind(delta, dim=-2)

    # torsion angle is angle from axb to bxc counterclockwise around b
    # see https://www.math.fsu.edu/~quine/MB_10/6_torsion.pdf

    axb = torch.cross(a, b, dim=-1)
    bxc = torch.cross(b, c, dim=-1)

    # orthogonal basis in plane perpendicular to b
    # NOTE v1 and v2 are not unit but have the same magnitude
    v1 = axb
    v2 = torch.cross(torch.nn.functional.normalize(b, dim=-1), axb, dim=-1)

    x = torch.sum(bxc * v1, dim=-1)
    y = torch.sum(bxc * v2, dim=-1)
    phi = torch.atan2(y, x)

    return phi


@coordinates_to_dihedral.register
def _(input: torch.masked.MaskedTensor) -> torch.masked.MaskedTensor:
    mask = input.get_mask().all(dim=-1).all(dim=-1)
    out = torch.zeros(*input.shape[:-2], dtype=input.dtype, device=input.device)
    out[mask] = coordinates_to_dihedral(input.get_data()[mask])
    return torch.masked.masked_tensor(out, mask)
