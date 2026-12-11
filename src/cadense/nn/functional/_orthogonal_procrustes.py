from typing import Optional

import einops
import torch


def _weighted_mean(input: torch.Tensor, weights: torch.Tensor, dim: int = 0, keepdim: bool = False):
    a = torch.sum(input * weights, dim=dim, keepdim=True)
    b = torch.sum(weights, dim=dim, keepdim=True)
    out = a / b
    out[b == 0.0] = 0.0  # avoid nans for zero weights because they cause error in svd
    return out


def _make_procrustes_cloud(trans: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    r_cloud = einops.rearrange(rot, "b s i j -> b (s j) i")
    p_cloud = torch.cat([r_cloud, trans], dim=-2)
    return p_cloud


def orthogonal_procrustes_kabsch(
    trans: torch.Tensor,
    rot: torch.Tensor,
    trans_hat: torch.Tensor,
    rot_hat: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    driver: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kabsch algorithm for alignment of SE(3) frames, defined as an orthogonal Procrustes problem."""
    _, D = trans.shape[-2:]
    assert trans.shape == trans_hat.shape
    assert rot.shape == rot_hat.shape

    if weights is None:
        weights = torch.ones(*trans.shape, dtype=trans.dtype, device=trans.device)
    else:
        weights = einops.repeat(weights, "b l -> b l d", d=D)

    if mask is None:
        mask = torch.ones(*trans.shape, dtype=trans.dtype, device=trans.device)
    else:
        mask = einops.repeat(mask, "b l -> b l d", d=D)

    weights = weights * mask.to(weights.dtype)

    t_mean = _weighted_mean(trans, weights, dim=-2, keepdim=True)
    t_mean_hat = _weighted_mean(trans_hat, weights, dim=-2, keepdim=True)

    trans_c = trans - t_mean
    trans_hat_c = trans_hat - t_mean_hat

    p = _make_procrustes_cloud(trans_c, rot)
    p_hat = _make_procrustes_cloud(trans_hat_c, rot_hat)

    # repeat and interleave mask for points assigned to each residue
    mask = _make_procrustes_cloud(mask, einops.repeat(mask, "b l d -> b l d c", c=D))

    H = torch.einsum("...mi,...mj,...mj->...ij", p, p_hat, mask)  # check order
    u, _, vh = torch.linalg.svd(H, driver=driver)

    r = torch.einsum("...ki,...jk->...ij", vh, u)  # V U^T

    sign = torch.cat(
        [torch.ones(*p.shape[:-2], D - 1, device=p.device, dtype=p.dtype), torch.linalg.det(r).unsqueeze(-1)], dim=-1
    )
    r_align = torch.einsum("...ij,...j->...ij", r, sign)

    t_align = t_mean_hat.squeeze(1) - torch.einsum("...ij,...j ->...i", r_align, t_mean.squeeze(1))

    return t_align, r_align
