import torch


def interp(x_new: torch.Tensor, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Vectorized interpolation of y values at x_new given x and y values.

    Args:
        x_new (torch.Tensor): new x values to interpolate at. Shape [bs, nchannels] or [bs]
        x (torch.Tensor): x values of shape [nchannels, n_gridpoints]
        y (torch.Tensor): y values of shape [nchannels, n_gridpoints]

    Returns
    -------
        torch.Tensor: Interpolated y values at x_new of same shape as x_new.
    """
    have_unsqueezed = False
    if x_new.ndim == 1:
        x_new = x_new.unsqueeze(0)
        have_unsqueezed = True
    x_new = x_new.permute(1, 0)
    nchannels, bs = x_new.shape

    idx_stop = torch.sum(x_new[..., None] > x[:, None, :], dim=-1).long()
    idx_stop = torch.clamp(idx_stop, max=x.shape[-1] - 1)
    idx_start = torch.clamp(idx_stop - 1, min=0)

    # Get x values.
    x = x.expand(nchannels, x.shape[-1])
    x_start = torch.gather(x, dim=-1, index=idx_start)
    x_stop = torch.gather(x, dim=-1, index=idx_stop)

    # Compute weights for linear interpolation.
    delta = torch.clamp(x_stop - x_start, min=eps)
    weight = torch.clamp((x_new - x_start) / delta, min=0.0, max=1.0)

    # Get y range for interpolation.
    y = y.expand(nchannels, y.shape[-1])
    y_start = torch.gather(y, dim=-1, index=idx_start)
    y_stop = torch.gather(y, dim=-1, index=idx_stop)

    # Linearly interpolate.
    interp_y = torch.lerp(y_start, y_stop, weight)

    # Output should be of shape (..., bs, noise_levels)
    interp_y = interp_y.permute(-1, -2)

    # Ensure same shape as x_new.
    if have_unsqueezed:
        interp_y = interp_y.squeeze(-2)

    return interp_y
