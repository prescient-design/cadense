from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from cadense import ModelingAuxData, ModelingTask, ProteinBBT

from ._multitrack_io import MultiTrackBlockInput

_MAX_NUM_NOISE_LEVELS = 5

class SimpleEmbedding1D(nn.Module):
    def __init__(
        self,
        d1_out: int,
        noise_embedding_dim: int = 8,
        use_plm_embedding: bool = True,
        plm_embedding_dim: int = 32,
        plm_num_layers: int = 0,  # NOTE: defaults to last embedding layer
        use_desired_at_interface: bool = True,
    ):
        super().__init__()
        self.d1_out = d1_out

        self.noise_embedding_dim = noise_embedding_dim
        self.res_bb_noise_embedding = nn.Embedding(_MAX_NUM_NOISE_LEVELS, noise_embedding_dim)
        self.res_sc_noise_embedding = nn.Embedding(_MAX_NUM_NOISE_LEVELS, noise_embedding_dim)

        total_dim = (
            2 * (noise_embedding_dim + 1) + 1 + 21
        )  # 2 noise_levels + 2 keep_fixed vars + 1 confidence + 21 residue types

        self.use_plm_embedding = use_plm_embedding
        if self.use_plm_embedding:
            total_dim += d1_out
            self.plm_embedding_dim = plm_embedding_dim
            self.plm_num_layers = plm_num_layers
            self.plm_embedding_combine = nn.Parameter(torch.zeros(plm_num_layers + 1, dtype=torch.float32))
            self.plm_embedding_mlp = nn.Sequential(
                nn.LayerNorm(plm_embedding_dim),
                nn.Linear(plm_embedding_dim, d1_out),
                nn.ReLU(),
            )

        self.use_desired_at_interface = use_desired_at_interface
        if self.use_desired_at_interface:
            total_dim += 1

        self.linear_proj_1d = nn.Linear(total_dim, d1_out, bias=False)

    def forward(
        self, pt: ProteinBBT, aux: ModelingAuxData, task: ModelingTask, t: torch.Tensor = None
    ) -> torch.Tensor:
        # NOTE: t unused - placeholder for API call signature for testing
        # TODO: remove t from signature after further testing
        residue_type = pt.residue_type

        res_ohe = F.one_hot(residue_type, num_classes=21)

        res_bb_keep_fixed = task.res_bb_keep_fixed.get_data().unsqueeze(-1).to(dtype=res_ohe.dtype)
        res_sc_keep_fixed = task.res_sc_keep_fixed.get_data().unsqueeze(-1).to(dtype=res_ohe.dtype)

        res_bb_noise = task.res_bb_noise_levels.get_data()
        res_sc_noise = task.res_sc_noise_levels.get_data()

        res_confidence = (
            aux.res_confidence.get_data() if aux.res_confidence is not None else pt.bb_mask.to(dtype=res_ohe.dtype)
        )
        res_confidence = res_confidence.unsqueeze(-1)

        z1d_features = [
            res_ohe,
            self.res_bb_noise_embedding(res_bb_noise),
            self.res_sc_noise_embedding(res_sc_noise),
            res_bb_keep_fixed,
            res_sc_keep_fixed,
            res_confidence,
        ]

        if self.use_plm_embedding:
            if isinstance(aux.plm_embedding_1d, torch.masked.MaskedTensor):
                plm_embedding = aux.plm_embedding_1d.get_data().to(self.plm_embedding_combine.dtype)
            else:
                plm_embedding = aux.plm_embedding_1d.to(
                    self.plm_embedding_combine.dtype
                )  # [B, L, (num_layers + 1) * plm_embedding_dim]
            B, L, _ = plm_embedding.shape
            plm_embedding = plm_embedding.view(B, L, self.plm_num_layers + 1, self.plm_embedding_dim)
            plm_embedding = (self.plm_embedding_combine.softmax(0).unsqueeze(0) @ plm_embedding).squeeze(2)
            plm_embedding = self.plm_embedding_mlp(plm_embedding)
            z1d_features.append(plm_embedding)

        if self.use_desired_at_interface:
            res_desired_at_interface = aux.res_desired_at_interface.get_data().unsqueeze(-1)
            z1d_features.append(res_desired_at_interface)

        z1d = torch.cat(z1d_features, dim=-1)
        z1d = self.linear_proj_1d(z1d)

        return z1d


class RelativePositionEncoding2D(nn.Module):
    def __init__(
        self,
        d2_out: int,
        bins: int = 32,
        use_plm_embedding: bool = True,
        plm_embedding_dim: int = 32,
    ):
        super().__init__()
        self.d2_out = d2_out
        self.bins = bins
        self.num_classes = 2 * bins + 3
        # NOTE: an additional offset is used so that the 0th position is reserved for masked pairs.
        self.total_dim = self.num_classes + 1
        self.use_plm_embedding = use_plm_embedding
        self.plm_embedding_dim = plm_embedding_dim

        self.use_plm_embedding = use_plm_embedding
        if self.use_plm_embedding:
            self.plm_embedding_dim = plm_embedding_dim
            self.total_dim += plm_embedding_dim

        self.linear_proj_2d = nn.Linear(self.total_dim, self.d2_out, bias=False)

    def forward(
        self, pt: ProteinBBT, aux: ModelingAuxData, task: ModelingTask, t: torch.Tensor = None
    ) -> torch.Tensor:
        # TODO: remove t from signature after further testing
        dtype = pt.torsions.dtype
        group_index = pt.topology.group_index
        residue_index = pt.topology.residue_index
        chain_index = pt.topology.chain_index
        mask = pt.bb_mask

        group_index_same = group_index[..., None, :] == group_index[..., :, None]  # [B, L, L]
        group_index_same = group_index_same.to(dtype=dtype).unsqueeze(-1)

        diff = residue_index[:, None, :] - residue_index[:, :, None]
        diff = diff.clamp(-self.bins, self.bins)
        diff = diff + self.bins + 1  # Add 1 to adjust for padding index.

        # if residues are on different chains, set different chain index = 2 * bins + 2
        on_different_chain = chain_index[:, None, :] != chain_index[:, :, None]
        diff[on_different_chain] = 2 * self.bins + 2

        mask = mask[:, None, :] * mask[:, :, None]
        diff[~mask] = 0

        z2d_features = [
            F.one_hot(diff, num_classes=self.num_classes).to(dtype=dtype),
            group_index_same,
        ]

        if self.use_plm_embedding:
            assert aux.plm_embedding_2d is not None
            plm_embedding = aux.plm_embedding_2d.get_data()  # [B, L, L, plm_embedding_dim]
            z2d_features.append(plm_embedding)

        z2d = torch.cat(z2d_features, dim=-1)
        z2d = self.linear_proj_2d(z2d)
        return z2d


class OuterSum(nn.Module):
    def __init__(self, d_1d: int, d_2d: int):
        super().__init__()
        self.linear_1 = nn.Linear(d_1d, d_2d, bias=False)
        self.linear_2 = nn.Linear(d_1d, d_2d, bias=False)

    def forward(self, z1d: torch.Tensor) -> torch.Tensor:
        a = self.linear_1(z1d)
        b = self.linear_2(z1d)
        z1dto2d = a[:, None, :, :] + b[:, :, None, :]
        return z1dto2d


class MultiTrackEmbeddingMixer(nn.Module):
    def __init__(
        self,
        embedding_1d: nn.Module,
        embedding_2d: nn.Module,
    ):
        super().__init__()
        self.embedding_1d = embedding_1d
        self.d_1d = self.embedding_1d.d1_out

        self.nonlinear_proj_1d = nn.Sequential(
            nn.LayerNorm(self.d_1d),
            nn.Linear(self.d_1d, self.d_1d, bias=True),
            nn.ReLU(),
            nn.Linear(self.d_1d, self.d_1d, bias=True),
        )

        self.premix_1d = nn.Sequential(
            nn.LayerNorm(self.d_1d),
            nn.Linear(self.d_1d, self.d_1d, bias=True),
            nn.ReLU(),
        )

        self.embedding_2d = embedding_2d
        self.d_2d = self.embedding_2d.d2_out
        self.d1tod2_mixer = OuterSum(self.d_1d, self.d_2d)

        self.postmix_2d = nn.Sequential(
            nn.LayerNorm(self.d_2d),
            nn.Linear(self.d_2d, self.d_2d, bias=True),
            nn.ReLU(),
        )

    def forward(self, p: ProteinBBT, aux: ModelingAuxData, task: ModelingTask) -> MultiTrackBlockInput:
        """Forward pass.

        Parameters
        ----------
        p : ProteinBBTLogit
            Protein object.
        aux : ModelingAuxData
            Aux data.
        task : ModelingTask
            Modeling task.
        """
        B = p.batch_size[0]

        z1d_input = self.embedding_1d(p, aux, task, None)
        z1d = self.nonlinear_proj_1d(z1d_input)

        z2d_input = self.embedding_2d(p, aux, task, None)
        z2d = z2d_input + self.postmix_2d(self.d1tod2_mixer(self.premix_1d(z1d_input)))

        mt_input = MultiTrackBlockInput(
            z0d=None,
            z1d=z1d_input,
            z2d=z2d_input,  # NOTE: contains relative position encoding
            f_bb=None,
            f_com=None,
            p=None,
            t=None,
            batch_size=[B],
        )

        mt_init = MultiTrackBlockInput(
            z0d=None,
            z1d=z1d,
            z2d=z2d,  # NOTE: contains relative position encoding
            f_bb=None,
            f_com=None,
            p=p,  # NOTE: p needed for bb_mask in input conditioning stack
            t=None,
            batch_size=[B],
        )

        return mt_init, mt_input
