import einops
import torch
from torch import nn

from cadense.nn import RandomFourierEDM2, Transition
from cadense.nn.functional import bb_xyz_to_t2d, get_backbone_coords

from ._multitrack_io import MultiTrackBlockInput


def _unwrap_masked(x):
    if isinstance(x, torch.masked.MaskedTensor):
        return x.get_data()
    return x

class DiffusionConditioner(nn.Module):
    def __init__(
        self,
        *,
        d_1d: int,
        d_2d: int,
        num_transitions_1d: int = 2,
        num_transitions_2d: int = 2,
        channel_multiplier: int = 4,
        t_emb_dim: int = 128,
        use_self_conditioning: bool = False,
    ):
        super().__init__()
        self.d_1d = d_1d
        self.d_2d = d_2d
        self.num_transitions_1d = num_transitions_1d
        self.num_transitions_2d = num_transitions_2d
        self.channel_multiplier = channel_multiplier
        self.t_emb_dim = t_emb_dim
        self.use_self_conditioning = use_self_conditioning

        self.sequence_embed = nn.Sequential(
            nn.Linear(21, self.d_1d),  # TODO: import 21 from constants
            nn.ReLU(),
        )

        self.nonlinear_z1d = nn.Sequential(
            nn.LayerNorm(self.d_1d * 4),
            nn.Linear(self.d_1d * 4, self.d_1d, bias=True),
            nn.ReLU(),
            nn.Linear(self.d_1d, self.d_1d, bias=True),
        )
        self.transitions_1d = nn.ModuleList(
            [Transition(self.d_1d, self.channel_multiplier) for _ in range(num_transitions_1d)]
        )

        self.linear_t2d = nn.Linear(
            32 + 6 + 1, self.d_2d, bias=False
        )  # 32 rbf bases over distance, 6 angles, 1 confidence

        self.nonlinear_z2d = nn.Sequential(
            nn.LayerNorm(self.d_2d * 4),
            nn.Linear(self.d_2d * 4, self.d_2d, bias=True),
            nn.ReLU(),
            nn.Linear(self.d_2d, self.d_2d, bias=True),
        )
        self.transitions_2d = nn.ModuleList(
            Transition(self.d_2d, self.channel_multiplier) for _ in range(num_transitions_2d)
        )

        self.time_embedding_1d = nn.Sequential(
            RandomFourierEDM2(dim_out=self.t_emb_dim),
            nn.Linear(self.t_emb_dim, self.d_1d),
        )

        self.time_embedding_2d = nn.Sequential(
            RandomFourierEDM2(dim_out=self.t_emb_dim),
            nn.Linear(self.t_emb_dim, self.d_2d),
        )

        if self.use_self_conditioning:
            self.nonlinear_z1d_sc = nn.Sequential(
                nn.LayerNorm(self.d_1d),
                nn.Linear(self.d_1d, self.d_1d, bias=True),
                nn.ReLU(),
                nn.Linear(self.d_1d, self.d_1d, bias=True),
            )
            self.nonlinear_z2d_sc = nn.Sequential(
                nn.LayerNorm(self.d_2d),
                nn.Linear(self.d_2d, self.d_2d, bias=True),
                nn.ReLU(),
                nn.Linear(self.d_2d, self.d_2d, bias=True),
            )

    def forward(
        self,
        mt_trunk: MultiTrackBlockInput,
        mt_base: MultiTrackBlockInput,
        t: torch.Tensor,
        mt_prev: MultiTrackBlockInput = None,
    ) -> MultiTrackBlockInput:
        _, L = mt_trunk.z1d.shape[:2]

        # NOTE: mt_trunk.p should be noised ProteinBBTLogit
        # TODO: add some handling that checks for this
        residue_type_logits = _unwrap_masked(mt_trunk.p.residue_type_logits)

        z1d_features = [
            mt_trunk.z1d,
            mt_base.z1d,
            self.sequence_embed(residue_type_logits),
            einops.repeat(self.time_embedding_1d(t), "B d -> B L d", L=L),
        ]
        z1d = torch.cat(z1d_features, dim=-1)
        z1d = self.nonlinear_z1d(z1d)

        confidence = mt_trunk.p.bb_mask  # [B, L]
        global_frames, _ = mt_trunk.p.global_frames  # Rigid [B, L, 6, *], [B, L, 6]
        xyz_bb = get_backbone_coords(global_frames.r[:, :, 0], global_frames.t[:, :, 0])  # [B, L, 3, 3]
        t2d = bb_xyz_to_t2d(xyz_bb, confidence)  # [B, L, L, 32 + 6 + 1]
        z_t2d = self.linear_t2d(t2d)

        z2d_features = [
            mt_trunk.z2d,
            mt_base.z2d,
            z_t2d,
            einops.repeat(self.time_embedding_2d(t), "B d -> B L1 L2 d", L1=L, L2=L),
        ]
        z2d = torch.cat(z2d_features, dim=-1)
        z2d = self.nonlinear_z2d(z2d)

        if self.use_self_conditioning:
            # TODO: clone seems required to suppress errors in checkpointing. investigate why
            z1d_prev = mt_prev.z1d.clone() if mt_prev is not None else torch.zeros_like(z1d)
            z2d_prev = mt_prev.z2d.clone() if mt_prev is not None else torch.zeros_like(z2d)
            z1d = z1d + self.nonlinear_z1d_sc(z1d_prev)
            z2d = z2d + self.nonlinear_z2d_sc(z2d_prev)

        for trans_1d in self.transitions_1d:
            z1d = z1d + trans_1d(z1d)

        for trans_2d in self.transitions_2d:
            z2d = z2d + trans_2d(z2d)

        mt_trunk = MultiTrackBlockInput(
            z0d=mt_trunk.z0d,
            z1d=z1d,
            z2d=z2d,
            f_bb=mt_trunk.f_bb,
            f_com=mt_trunk.f_com,
            p=mt_trunk.p,
            t=t,
            batch_size=mt_trunk.batch_size,
        )
        return mt_trunk
