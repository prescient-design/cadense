import torch

from cadense import ModelingProblem, MPAnnT, ProteinBBT
from cadense.utils import project_protein_bbt_to_zero_com


class StructureModelingProblemTransform:
    """Transform to elevate a ProteinAnn "pair" to an MPAnnT "triple"".

    This will create a ModelingProblem that specifies active bb and sc DOFs.
    """

    def __call__(self, pair: tuple[ProteinBBT, dict]) -> MPAnnT:
        """Modify a ProtAndAnns object into a MPAnnT object.

        The MPAnnT object will have an empty ModelingProblem with no active DOFs.
        """
        def _mall(x):
            return torch.masked.MaskedTensor(x, torch.ones(x.shape, dtype=torch.bool, device=x.device))
        
        protein, annotations = pair
        assert isinstance(protein, ProteinBBT), f"{type(protein)=}"
        # Create an empty modeling problem
        mp = ModelingProblem.from_protein_bbt(protein)

        # Noise bbs and sidechains
        mp.task.res_bb_keep_fixed = _mall(torch.zeros_like(mp.task.res_bb_keep_fixed.get_data()))
        mp.task.res_sc_keep_fixed = _mall(torch.zeros_like(mp.task.res_sc_keep_fixed.get_data()))

        mp.p = project_protein_bbt_to_zero_com(mp.p, recompute_group_com=True)

        # FIXME timestep sampling probably does not belong in the dataloader
        # TODO understand how this interacts with sampling
        timestep = torch.rand(protein.B, dtype=torch.float32, device=protein.device)
        return MPAnnT(
            mp,
            annotations,
            timestep,
        )
