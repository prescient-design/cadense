import math

import numpy as np
import torch

from cadense.nn import RandomFourierEDM2
from cadense.nn._sinusoidal_embedding import SinusoidalBasis


class RadialEmbedding(torch.nn.Module):
    """Base class for radial embedding."""

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """Apply radial embedding.

        Parameters
        ----------
        r: torch.Tensor [*]
            distances

        Returns
        -------
        torch.Tensor [*, nc_radial]
            radial embedding
        """
        raise NotImplementedError("Subclasses must implement this method.")


class RadialFourierEmbedding(RadialEmbedding):
    """Fourier radial embedding."""

    def __init__(self, rmax, d):
        """RadialFourierEmbedding.

        Parameters
        ----------
        rmax: float
            maximum distance
        d: int
            number of dimensions
        """
        super().__init__()
        self.rmax = rmax
        self.d = d
        self.fourier_embedding = RandomFourierEDM2(dim_out=d)

    def forward(self, r):
        """Forward pass.

        Parameters
        ----------
        r: torch.Tensor [*]
            distances

        Returns
        -------
        torch.Tensor [*, d]
            radial embedding
        """
        return self.fourier_embedding((r / self.rmax).clamp(max=1.0))


class RadialSinusoidalEmbedding(RadialEmbedding):
    def __init__(self, rmax: float, d: int) -> None:
        """RadialSinusoidalEmbedding.

        Parameters
        ----------
        rmax: float
            maximum distance
        d: int
            number of dimensions
        """
        super().__init__()
        self.rmax = rmax
        self.d = d
        self.sinusoidal_embedding = SinusoidalBasis(d, rmax)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        r: torch.Tensor [*]
            distances

        Returns
        -------
        torch.Tensor [*, d]
            radial embedding
        """
        return self.sinusoidal_embedding(r)


class RadialBesselEmbedding(RadialEmbedding):
    """Bessel function radial embedding from NequIP https://www.nature.com/articles/s41467-022-29939-5.

    Parameters
    ----------
    nc_radial: int
        Number of basis functions for radial embedding.
    rmax : float
        Radial cutoff for envelope function.

    Returns
    -------
    torch.Tensor [*, nc_radial]
        Radial embedding.

    """

    def __init__(self, nc_radial: int, rmax: float, use_envelope: bool = False, normalize_by_x: bool = False) -> None:
        super().__init__()
        self.nc_radial = nc_radial
        self.rmax = rmax

        bessel_weights = torch.linspace(start=1.0, end=self.nc_radial, steps=self.nc_radial) * math.pi
        self.bessel_weights = torch.nn.Parameter(bessel_weights, requires_grad=True)
        self.prefactor = 2.0 / self.rmax
        self.use_envelope = use_envelope
        self.normalize_by_x = normalize_by_x

    def envelope_function(self, x: torch.Tensor, p: int = 6) -> torch.Tensor:
        """Compute the envelope function from DimeNet https://arxiv.org/pdf/2003.0312."""
        env = 1 - ((p + 1) * (p + 2) / 2) * (x**p) + (p * (p + 2)) * x ** (p + 1) - (p * (p + 1) / 2) * x ** (p + 2)

        return env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the radial embedding for input tensor x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [*]

        Returns
        -------
        torch.Tensor
            Radial embedding of shape [*, nc_radial]

        """
        scaled_x = x / self.rmax
        arg = torch.sin(self.bessel_weights * scaled_x.unsqueeze(-1))

        if self.use_envelope:
            env = self.envelope_function(scaled_x)
            arg = arg * env.unsqueeze(-1)

        if self.normalize_by_x:
            arg = arg / (x.unsqueeze(-1))

        return self.prefactor * arg


class RadialLearnedEmbedding(RadialEmbedding):
    """
    Learned radial embedding from https://arxiv.org/pdf/2211.12773.pdf.

    Parameters
    ----------
    num_bins : int
        Number of bins for discretization.
    nc_radial : int
        Desired output embedding dimension.
    rmax : float
        Radial cutoff (maximum support for discretization).
    rmin : float
        Minimum support for discretization. Must be greater than zero.
    bin_strategy : str
        Strategy for bin discretization. Options are 'linear', 'log', and 'polynomial_<degree>'.

    Returns
    -------
    torch.Tensor [*, nc_radial]
        Learned radial embedding.
    """

    def __init__(self, num_bins: int, rmax: float, nc_radial: int, rmin: float, bin_strategy: str = "linear") -> None:
        super().__init__()

        self.num_bins = num_bins
        self.nc_radial = nc_radial
        self.rmax = rmax
        self.rmin = rmin
        self.bin_strategy = bin_strategy

        assert rmin < rmax, "rmin must be less than rmax"
        assert rmin > 0, "rmin must be greater than zero"

        self._initialize_bin_centers()
        self._initialize_parameters()

    def _initialize_bin_centers(self):
        if self.bin_strategy == "linear":
            xcenters_internal = torch.linspace(start=0, end=1, steps=self.num_bins)
            xcenters = self.rmin + (self.rmax - self.rmin) * xcenters_internal
        elif self.bin_strategy == "log":
            xcenters_internal = torch.linspace(start=np.log(self.rmin), end=np.log(self.rmax), steps=self.num_bins)
            xcenters = torch.exp(xcenters_internal)
        elif "polynomial" in self.bin_strategy:
            assert "_" in self.bin_strategy, "Polynomial bin strategy must be in the form 'polynomial_<degree>'"
            self.degree = int(self.bin_strategy.split("_")[1])
            xcenters_internal = torch.linspace(start=0, end=1, steps=self.num_bins)
            xcenters = self.rmin + (self.rmax - self.rmin) * xcenters_internal**self.degree
        else:
            raise ValueError(f"Invalid bin strategy: {self.bin_strategy}")

        self.register_buffer("xcenters_internal", xcenters_internal)
        self.register_buffer("xcenters", xcenters)

    def _initialize_parameters(self):
        self.h = torch.nn.Parameter(torch.randn(self.num_bins, self.nc_radial))
        self.g = torch.nn.Parameter(torch.randn(self.num_bins, self.nc_radial))

    def smoothness_loss(self):
        """
        Compute the smoothness loss for the parameters h and g.

        Returns
        -------
        torch.Tensor
            Smoothness loss.
        """
        lh = (self.h[1:, :] - self.h[:-1, :]).norm(dim=1).sum() / self.h[:-1, :].norm(dim=1).sum()
        lg = (self.g[1:, :] - self.g[:-1, :]).norm(dim=1).sum() / self.g[:-1, :].norm(dim=1).sum()

        return (lh + lg) / 2.0

    @staticmethod
    def cubic_interpolation(t: torch.Tensor):
        """
        Perform cubic interpolation.

        Parameters
        ----------
        t : torch.Tensor
            Input tensor for interpolation.

        Returns
        -------
        tuple of torch.Tensors
            Interpolation coefficients.
        """
        c1 = 2 * t**3 - 3 * t**2 + 1
        c2 = 1 - c1
        c3 = t**3 - 2 * t**2 + t
        c4 = t**3 - t**2
        return c1, c2, c3, c4

    def transform_to_internal(self, x: torch.Tensor) -> torch.Tensor:
        """Transform data to internal coordinates for interpolation."""
        if self.bin_strategy == "log":
            x_internal = torch.log(x)
        elif "polynomial" in self.bin_strategy:
            x_internal = ((x - self.rmin) / (self.rmax - self.rmin)).pow(1 / self.degree)
        elif self.bin_strategy == "linear":
            x_internal = (x - self.rmin) / (self.rmax - self.rmin)
        else:
            raise ValueError(f"Invalid bin strategy: {self.bin_strategy}")

        return x_internal

    def compute_interpolation_t(
        self, x_internal: torch.Tensor, idx_lower: torch.Tensor, idx_upper: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the interpolation parameter t.

        Parameters
        ----------
        x_internal : torch.Tensor
            Internal coordinates for interpolation.
        idx_lower : torch.Tensor
            Lower bin indices.
        idx_upper : torch.Tensor
            Upper bin indices.

        Returns
        -------
        torch.Tensor
            Interpolation parameter t.
        """
        return (x_internal - self.xcenters_internal[idx_lower]) / (
            self.xcenters_internal[idx_upper] - self.xcenters_internal[idx_lower]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the radial embedding for input tensor x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [*].

        Returns
        -------
        torch.Tensor
            Radial embedding of shape [*, nc_radial].
        """
        x = torch.clamp(x, min=self.rmin, max=self.rmax)

        idx_lower = torch.searchsorted(self.xcenters, x, right=True) - 1
        idx_upper = torch.clamp(idx_lower + 1, min=0, max=self.num_bins - 1)

        x_internal = self.transform_to_internal(x)
        t = self.compute_interpolation_t(x_internal, idx_lower, idx_upper)

        c1, c2, c3, c4 = self.cubic_interpolation(t)

        interpolated = (
            c1.unsqueeze(-1) * self.h[idx_lower, :]
            + c2.unsqueeze(-1) * self.h[idx_upper, :]
            + c3.unsqueeze(-1) * self.g[idx_lower, :]
            + c4.unsqueeze(-1) * self.g[idx_upper, :]
        )

        return interpolated  # [*, nc_radial]
