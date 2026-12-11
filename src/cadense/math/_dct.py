import einops
import torch


def _dct_ii_direct(input, dim=-1):
    # see https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html#scipy.fft.dct
    # equivalent to scipy.fft.dct(input.numpy(), type=2, norm="backward")

    input = input.transpose(dim, -1)

    N = input.shape[-1]
    n = einops.rearrange(torch.arange(N, dtype=input.dtype, device=input.device), "n -> 1 n")
    k = einops.rearrange(torch.arange(N, dtype=input.dtype, device=input.device), "k -> k 1")
    A = torch.cos(torch.pi * k * (2 * n + 1) / (2 * N))
    output = 2 * torch.einsum("kn,...n->...k", A, input)

    return output.transpose(dim, -1)


def _dct_ii_fft(input, dim=-1):
    input = input.transpose(dim, -1)

    # see https://dsp.stackexchange.com/questions/2807/fast-cosine-transform-via-fft
    N = input.shape[-1]

    y = torch.zeros(*input.shape[:-1], 2 * N, device=input.device, dtype=input.dtype)
    y[..., :N] = input
    y[..., N:] = input.flip((-1,))

    output = torch.fft.fft(y)[..., :N]

    k = torch.arange(N, device=input.device, dtype=input.dtype)
    output *= torch.exp(-1j * torch.pi * k / (2 * N))

    output = output.transpose(dim, -1)

    return output.real


def _idct_ii_direct(input, dim=-1):
    input = input.transpose(dim, -1)

    N = input.shape[-1]
    n = einops.rearrange(torch.arange(N, dtype=input.dtype, device=input.device), "n -> 1 n")
    k = einops.rearrange(torch.arange(N, dtype=input.dtype, device=input.device), "k -> k 1")

    A = torch.cos(torch.pi * n * (2 * k + 1) / (2 * N))

    output = (1 / N) * (-input[..., :1] / 2 + torch.einsum("kn,...n->...k", A, input))

    return output.transpose(dim, -1)


def _idct_ii_fft(input, dim=-1):
    input = input.transpose(dim, -1)

    N = input.shape[-1]
    k = torch.arange(N, dtype=input.dtype, device=input.device)

    # Makhoul 9a
    yk_half = torch.exp(1j * torch.pi * k / (2 * N)) * input

    # Makhoul 12,13
    yk = torch.cat(
        [
            yk_half,
            torch.zeros(*input.shape[:-1], 1, dtype=input.dtype, device=input.device),
            yk_half[..., 1:].conj().flip((-1,)),
        ],
        dim=-1,
    )

    yn = torch.fft.ifft(yk)

    output = yn[..., :N].real

    return output.transpose(dim, -1)
