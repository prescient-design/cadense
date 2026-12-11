import warnings
from importlib.metadata import PackageNotFoundError, version

import tensordict
import torch

from ._bbt_utils import (
    backbone_positions_to_frames,
    bbt_to_global_frames,
    get_bbt_rigid_group_default_frames,
    get_pi_periodicity_mask,
    global_frames_to_atom_wide,
    make_backbone_default_atom_positions,
    res_type_tensor_to_string,
    residue_type_to_ideal_torsions_mask,
)
from ._modeling_problem import ModelingAuxData, ModelingProblem, ModelingTask, MPAnnT, ProtAndAnns
from ._protein_bbt import (
    ProteinBBT,
    ProteinBBTTangent,
    ProteinBBTTangentCoefficient,
    ProteinTopology,
)
from ._residue_array import (
    ResidueArray,
    atom_array_to_atom_wide,
    atom_wide_to_atom_array,
    atom_wide_to_backbone_dihedrals,
    atom_wide_to_biopython_structure,
    atom_wide_to_local_torsions,
    atom_wide_to_pdb_string,
    atom_wide_to_trajectory,
    trajectory_to_atom_wide,
)
from ._rigid import Rigid, RigidTangent, RigidTangentCoefficient

try:
    __version__ = version("cadense")
except PackageNotFoundError:
    __version__ = "unknown version"

tensordict.set_lazy_legacy(False).set()


# NOTE torch.masked emits warnings with stacklevel=2 which makes the module be the one associated with the caller so we filter by message instead
warnings.filterwarnings(
    "ignore", message="The PyTorch API of MaskedTensors is in prototype stage and will change in the near future."
)


def _masked_to(self: torch.masked.MaskedTensor, *args, **kwargs):
    data = self.get_data().to(*args, **kwargs)
    mask = self.get_mask().to(device=data.device)
    return torch.masked.as_masked_tensor(data, mask)


# FIXME overwriting method like this is not ideal since
# behavior now depends on whether cadense has been imported.
# Ideally this will be fixed upstream
torch.masked.MaskedTensor.to = _masked_to
