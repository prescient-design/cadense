import einops
import torch


def identity_matrix(d, size, dtype=None, layout=torch.strided, device=None, requires_grad=False):
    shape_str = str.join(" ", map(lambda s: f"{s:d}", size))
    I = einops.repeat(
        torch.eye(d, dtype=dtype, layout=layout, device=device, requires_grad=requires_grad),
        f"i j -> {shape_str} i j",
    )
    return I
