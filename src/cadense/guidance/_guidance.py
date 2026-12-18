import torch

from cadense import ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics


class GuidanceModule(torch.nn.Module):
    """Base class for guidance modules."""

    def __init__(
        self,
        strength: float = 1.0,
        scale_sigma: float = 1.0,
    ):
        """Initialize guidance module.

        Parameters
        ----------
        strength : float, optional
            Strength of the guidance, by default 1.0
        scale_sigma
            Scaling factor for sigma noise, by default 1
        """
        super().__init__()
        self.strength = strength
        self.scale_sigma = scale_sigma
        self._radius_gyration = 5.0  # for rotational noise

    def _compute_sigma_noise(self, dynamics: ProteinBBTDynamics, t: torch.Tensor):
        """Compute sigma noise as the maximum of the noise in the dynamics schedules."""
        sigma_noise_bb_x = (
            dynamics.dynamics_rigid_bb.dynamics_t.scale
            * (
                dynamics.dynamics_rigid_bb.dynamics_t._apply_keep_fixed_mask(
                    dynamics.dynamics_rigid_bb.dynamics_t.schedule.sigma(t)
                ).max()
            ).item()
        )
        sigma_noise_bb_r = (
            self._radius_gyration
            * (
                dynamics.dynamics_rigid_bb.dynamics_r._apply_keep_fixed_mask(
                    dynamics.dynamics_rigid_bb.dynamics_r.schedule.sigma(t)
                ).max()
            ).item()
        )
        sigma_noise_torsion = (
            self._radius_gyration
            * (
                dynamics.dynamics_torsions._apply_keep_fixed_mask(dynamics.dynamics_torsions.schedule.sigma(t)).max()
            ).item()
        )
        _min_sigma_noise = 0.05  # TODO: investigate whether 0.0 is better
        sigma_noise = max(_min_sigma_noise, sigma_noise_bb_x, sigma_noise_bb_r, sigma_noise_torsion) * self.scale_sigma

        return sigma_noise

    def forward(
        self, pt: ProteinBBT, dynamics: ProteinBBTDynamics, t: torch.Tensor
    ) -> ProteinBBTTangent:
        """Compute gradients for ProteinBBT instance.

        Parameters
        ----------
        pt : ProteinBBT
            ProteinBBT instance
        dynamics : ProteinBBTDynamics
            ProteinBBTDynamics instance for the given ProteinBBT instance, for providing schedules
        t : torch.Tensor
            Time tensor
        """
        raise NotImplementedError
