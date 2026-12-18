from functools import partial

import torch

from cadense import ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics
from cadense.extern.openfold.np.residue_constants import atom_types

from ._grad import get_protein_bbt_grad
from ._guidance import GuidanceModule

INDEX_CA = atom_types.index("CA")


class TemplateResPairHarmonicPotentialGuidance(GuidanceModule):
    """Implementation of harmonic potential guidance module for residue pairs.

    Operates only on C-alpha atoms

    Parameters
    ----------
    p_template : ProteinBBTLogit
        Template protein, used to define the harmonic potential
    min_sigma_noise : float, optional
        Minimum sigma noise for clamping, intended to soften guidance at low noise level, by default 1.0
    zone_of_no_guidance : float, optional
        Difference in distance that will not be penalized, by default 0.0
    exclude_design_region : bool, optional
        Exclude residue type design region from guidance, by default False
    """

    def __init__(
        self,
        strength: float = 1.0,
        scale_sigma: float = 1.0,
        min_sigma_noise: float = 1.0,
        zone_of_no_guidance: float = 0.0,
        exclude_design_region: bool = False,
    ):
        super().__init__(strength=strength, scale_sigma=scale_sigma)
        self.min_sigma_noise = min_sigma_noise
        self.zone_of_no_guidance = zone_of_no_guidance
        self.exclude_design_region = exclude_design_region

    def set_template(self, p_template: ProteinBBT):
        bbt_xyz_atom_wide, _ = p_template.bbt_xyz_atom_wide
        xyz_ca = bbt_xyz_atom_wide[:, :, INDEX_CA]
        self._pair_wise_dist_template = self._compute_calpha_pairwise_distances(xyz_ca)

    def _compute_calpha_pairwise_distances(self, xyz_ca):
        return torch.linalg.norm(xyz_ca.unsqueeze(2) - xyz_ca.unsqueeze(1), dim=-1)

    def forward(
        self, pt: ProteinBBT, dynamics: ProteinBBTDynamics, t: torch.Tensor
    ) -> ProteinBBTTangent:
        sigma_noise = max(self._compute_sigma_noise(dynamics, t), self.min_sigma_noise)

        funcs = [
            partial(
                self._pairwise_harmonic_potential, sigma_noise=sigma_noise,
            ),
        ]

        # NOTE: sign convention
        return -self.strength * get_protein_bbt_grad(pt, *funcs)

    def _pairwise_harmonic_potential(self, pt, atom_wide_data, atom_wide_mask, sigma_noise):
        """Compute loss for intra-residue bond lengths violation.

        Parameters
        ----------
        pt : ProteinBBT
            ProteinBBT instance
        atom_wide_data : torch.Tensor
            Shape (B, L, naw, 3)
        atom_wide_mask : torch.Tensor
            Shape (B, L, naw, 3)

        Returns
        -------
        torch.Tensor
            Loss
        """
        # compute pairwise distances
        xyz_ca = atom_wide_data[:, :, INDEX_CA]  # (B, L, 3)
        pair_wise_dist = self._compute_calpha_pairwise_distances(xyz_ca)
        mask_ca = atom_wide_mask[:, :, INDEX_CA]
        mask_ca = mask_ca.to(xyz_ca.dtype)
        pair_wise_mask = mask_ca.unsqueeze(2) * mask_ca.unsqueeze(1)  # (B, L, L)
        # mask out diagonal
        pair_wise_mask = pair_wise_mask * (
            1 - torch.eye(pair_wise_mask.size(1), device=pair_wise_mask.device).unsqueeze(0)
        )

        # compute quadratic potential
        quadratic_potential = torch.relu(
            (self._pair_wise_dist_template - pair_wise_dist).square() - self.zone_of_no_guidance**2
        )
        loss = pair_wise_mask * quadratic_potential / (2 * sigma_noise**2)

        return loss.sum() / 2.0  # the extra 2 is for double-counting
