"""Compatibility model components for the paper's legacy Cadense-dist checkpoint.

The checkpoint predates the ``lmdd_denovo`` -> ``cadense`` package rename and
also predates removal of sequence-logit diffusion.  Cadense-dist inference kept
the sequence fixed, so the old structural model can be represented exactly on
the current fixed-sequence data model.  These components retain the old
parameter names and shapes while adapting their inputs and outputs to current
Cadense types.
"""

import math
from typing import Literal

import einops
import torch
from torch import nn
from torch.nn import functional as F

from cadense import ModelingAuxData, ModelingTask, ProteinBBT, ProteinBBTTangent, RigidTangent
from cadense._bbt_utils import (
    _bbt_to_global_frames_impl,
    bbt_n_torsions,
    get_bbt_rigid_group_default_frames,
)
from cadense.geometry import matrix_to_quaternion, quaternion_mean, quaternion_to_matrix
from cadense.model import DiffusionConditioner, ScorePreconditioner, ScoreReadoutBlock
from cadense.model._multitrack_blocks import LocalTriangularSelfAttention
from cadense.model._multitrack_blocks._base import MultiTrackBlockBase
from cadense.model._multitrack_io import MultiTrackBlockInput
from cadense.model._readout import _com_projection_bb, _com_projection_com
from cadense.model.enn import ENNBlock
from cadense.nn import Linear
from cadense.nn._triangle_attention import Attention
from cadense.nn.functional import bb_xyz_to_t2d, get_backbone_coords

_NUM_RESIDUE_TYPES = 21
_MAX_NUM_NOISE_LEVELS = 5
_LEGACY_SEQUENCE_TARGET_PROBABILITY = 0.99


def fixed_sequence_logits(
    residue_type: torch.Tensor,
    *,
    target_probability: float = _LEGACY_SEQUENCE_TARGET_PROBABILITY,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Recreate the zero-mean logits used for fixed sequences by lmdd_denovo."""
    if residue_type.is_floating_point() or residue_type.is_complex():
        raise ValueError("residue_type must be an integer tensor")
    if not 0.0 < target_probability < 1.0:
        raise ValueError("target_probability must be strictly between zero and one")

    target_logit = ((_NUM_RESIDUE_TYPES - 1) / _NUM_RESIDUE_TYPES) * math.log(
        target_probability * (_NUM_RESIDUE_TYPES - 1) / (1.0 - target_probability)
    )
    logits = torch.full(
        (*residue_type.shape, _NUM_RESIDUE_TYPES),
        -target_logit / (_NUM_RESIDUE_TYPES - 1),
        device=residue_type.device,
        dtype=dtype,
    )
    target = torch.full(
        (*residue_type.shape, 1),
        target_logit,
        device=residue_type.device,
        dtype=dtype,
    )
    return logits.scatter(-1, residue_type.clamp(0, _NUM_RESIDUE_TYPES - 1).unsqueeze(-1), target)


def _average_global_frames(
    pt: ProteinBBT,
    residue_type_logits: torch.Tensor,
):
    """Recreate ProteinBBTLogit.to_global_frames(method="average")."""
    batch_size, length = residue_type_logits.shape[:2]
    with torch.no_grad():
        residue_type_probs = F.softmax(residue_type_logits, dim=-1)

    default_frames = get_bbt_rigid_group_default_frames().to(
        dtype=pt.bb_frames.t.dtype,
        device=pt.bb_frames.t.device,
    )
    average_translation = (residue_type_probs[..., None, None] * default_frames.t).sum(dim=-3)

    quaternions = einops.repeat(
        matrix_to_quaternion(default_frames.r),
        "r f q -> b l f r q",
        b=batch_size,
        l=length,
        f=bbt_n_torsions,
        r=_NUM_RESIDUE_TYPES,
        q=4,
    )
    average_quaternion = quaternion_mean(
        quaternions,
        weights=einops.repeat(residue_type_probs, "b l r -> b l f r", f=bbt_n_torsions),
    )

    from cadense import Rigid

    averaged_default_frames = Rigid(
        average_translation,
        quaternion_to_matrix(average_quaternion),
        batch_size=(batch_size, length, bbt_n_torsions),
    )
    return _bbt_to_global_frames_impl(
        bb_frames=pt.bb_frames,
        bb_mask=pt.bb_mask,
        group_frames=pt.group_frames,
        torsions=pt.torsions,
        torsions_mask=pt.torsions_mask,
        default_frames=averaged_default_frames,
    )


class LegacyTransition(nn.Module):
    """The pre-August-2025 transition, including its trained output bias."""

    def __init__(self, n_channels: int, channel_multiplier: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(n_channels)
        hidden_channels = n_channels * channel_multiplier
        self.linear_a = Linear(n_channels, hidden_channels, bias=False, init="glorot")
        self.linear_b = Linear(n_channels, hidden_channels, bias=False, init="glorot")
        self.linear_out = nn.Linear(hidden_channels, n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        return self.linear_out(F.silu(self.linear_a(x)) * self.linear_b(x))


class CadenseDistEmbedding1D(nn.Module):
    """Old SimpleEmbedding1D specialized to the fixed-sequence inference task."""

    def __init__(
        self,
        d1_out: int,
        noise_embedding_dim: int = 8,
        use_plm_embedding: bool = True,
        plm_embedding_dim: int = 32,
        plm_num_layers: int = 0,
        use_desired_at_interface: bool = True,
    ):
        super().__init__()
        self.d1_out = d1_out
        self.noise_embedding_dim = noise_embedding_dim
        self.res_bb_noise_embedding = nn.Embedding(_MAX_NUM_NOISE_LEVELS, noise_embedding_dim)
        self.res_sc_noise_embedding = nn.Embedding(_MAX_NUM_NOISE_LEVELS, noise_embedding_dim)
        self.res_logits_noise_embed = nn.Embedding(_MAX_NUM_NOISE_LEVELS, noise_embedding_dim)

        total_dim = 3 * (noise_embedding_dim + 1) + 1 + _NUM_RESIDUE_TYPES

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
        self,
        pt: ProteinBBT,
        aux: ModelingAuxData,
        task: ModelingTask,
        t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del t
        residue_type = pt.residue_type.clamp(0, _NUM_RESIDUE_TYPES - 1)
        residue_one_hot = F.one_hot(residue_type, num_classes=_NUM_RESIDUE_TYPES)

        bb_keep_fixed = task.res_bb_keep_fixed.get_data().unsqueeze(-1).to(dtype=residue_one_hot.dtype)
        sc_keep_fixed = task.res_sc_keep_fixed.get_data().unsqueeze(-1).to(dtype=residue_one_hot.dtype)
        logits_keep_fixed = torch.ones_like(bb_keep_fixed)

        bb_noise = task.res_bb_noise_levels.get_data()
        sc_noise = task.res_sc_noise_levels.get_data()
        logits_noise = torch.zeros_like(bb_noise)

        confidence = aux.res_confidence.get_data() if aux.res_confidence is not None else pt.bb_mask
        confidence = confidence.unsqueeze(-1)

        features = [
            residue_one_hot,
            self.res_bb_noise_embedding(bb_noise),
            self.res_sc_noise_embedding(sc_noise),
            self.res_logits_noise_embed(logits_noise),
            bb_keep_fixed,
            sc_keep_fixed,
            logits_keep_fixed,
            confidence,
        ]

        if self.use_plm_embedding:
            if isinstance(aux.plm_embedding_1d, torch.masked.MaskedTensor):
                plm_embedding = aux.plm_embedding_1d.get_data()
            else:
                plm_embedding = aux.plm_embedding_1d
            plm_embedding = plm_embedding.to(self.plm_embedding_combine.dtype)
            batch_size, length, _ = plm_embedding.shape
            plm_embedding = plm_embedding.view(
                batch_size,
                length,
                self.plm_num_layers + 1,
                self.plm_embedding_dim,
            )
            plm_embedding = (
                self.plm_embedding_combine.softmax(0).unsqueeze(0) @ plm_embedding
            ).squeeze(2)
            features.append(self.plm_embedding_mlp(plm_embedding))

        if self.use_desired_at_interface:
            if aux.res_desired_at_interface is None:
                desired_at_interface = torch.zeros_like(confidence)
            else:
                desired_at_interface = aux.res_desired_at_interface.get_data().unsqueeze(-1)
            features.append(desired_at_interface)

        return self.linear_proj_1d(torch.cat(features, dim=-1))


class CadenseDistDiffusionConditioner(DiffusionConditioner):
    """Diffusion conditioner with legacy transitions and fixed sequence logits."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.transitions_1d = nn.ModuleList(
            LegacyTransition(self.d_1d, self.channel_multiplier) for _ in range(self.num_transitions_1d)
        )
        self.transitions_2d = nn.ModuleList(
            LegacyTransition(self.d_2d, self.channel_multiplier) for _ in range(self.num_transitions_2d)
        )

    def forward(
        self,
        mt_trunk: MultiTrackBlockInput,
        mt_base: MultiTrackBlockInput,
        t: torch.Tensor,
        mt_prev: MultiTrackBlockInput | None = None,
    ) -> MultiTrackBlockInput:
        _, length = mt_trunk.z1d.shape[:2]
        residue_type_logits = fixed_sequence_logits(
            mt_trunk.p.residue_type,
            dtype=mt_trunk.p.bb_frames.t.dtype,
        )

        z1d = torch.cat(
            [
                mt_trunk.z1d,
                mt_base.z1d,
                self.sequence_embed(residue_type_logits),
                einops.repeat(self.time_embedding_1d(t), "B d -> B L d", L=length),
            ],
            dim=-1,
        )
        z1d = self.nonlinear_z1d(z1d)

        confidence = mt_trunk.p.bb_mask
        global_frames, _ = _average_global_frames(mt_trunk.p, residue_type_logits)
        xyz_bb = get_backbone_coords(global_frames.r[:, :, 0], global_frames.t[:, :, 0])
        z_t2d = self.linear_t2d(bb_xyz_to_t2d(xyz_bb, confidence))

        z2d = torch.cat(
            [
                mt_trunk.z2d,
                mt_base.z2d,
                z_t2d,
                einops.repeat(self.time_embedding_2d(t), "B d -> B L1 L2 d", L1=length, L2=length),
            ],
            dim=-1,
        )
        z2d = self.nonlinear_z2d(z2d)

        if self.use_self_conditioning:
            z1d_prev = mt_prev.z1d.clone() if mt_prev is not None else torch.zeros_like(z1d)
            z2d_prev = mt_prev.z2d.clone() if mt_prev is not None else torch.zeros_like(z2d)
            z1d = z1d + self.nonlinear_z1d_sc(z1d_prev)
            z2d = z2d + self.nonlinear_z2d_sc(z2d_prev)

        for transition in self.transitions_1d:
            z1d = z1d + transition(z1d)
        for transition in self.transitions_2d:
            z2d = z2d + transition(z2d)

        return MultiTrackBlockInput(
            z0d=mt_trunk.z0d,
            z1d=z1d,
            z2d=z2d,
            f_bb=mt_trunk.f_bb,
            f_com=mt_trunk.f_com,
            p=mt_trunk.p,
            t=t,
            batch_size=mt_trunk.batch_size,
        )


class CadenseDistAttentionPairBias(MultiTrackBlockBase):
    """Pre-refactor pair-biased attention with its original state-dict names."""

    def __init__(
        self,
        d_hidden: int,
        inf: float = 1e9,
        attention_impl: Literal["basic", "flex"] = "basic",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_1d_num_heads = self.d_1d // d_hidden
        self.d_hidden = d_hidden
        self.inf = inf
        self.attention_impl = attention_impl

        self.layernorm_1d = nn.LayerNorm(self.d_1d)
        self.proj_2d = nn.Sequential(
            nn.LayerNorm(self.d_2d),
            Linear(self.d_2d, self.d_1d_num_heads, bias=False, init="final"),
        )
        self.mha = Attention(
            self.d_1d,
            self.d_1d,
            self.d_1d,
            self.d_hidden,
            self.d_1d_num_heads,
            gating=True,
        )
        self.transition_1d = LegacyTransition(self.d_1d, 4)
        nn.init.zeros_(self.transition_1d.linear_out.weight)

    def forward(self, mtb_input: MultiTrackBlockInput) -> MultiTrackBlockInput:
        z1d_input = mtb_input.z1d.clone()
        mask = einops.repeat(
            mtb_input.p.bb_mask.clone(),
            "... l -> ... h k l",
            h=self.d_1d_num_heads,
            k=z1d_input.shape[1],
        )
        pair_bias = einops.rearrange(self.proj_2d(mtb_input.z2d), "b ... h -> b h ...")
        update = self._checkpoint(
            self.mha,
            q_x=self.layernorm_1d(z1d_input),
            kv_x=self.layernorm_1d(z1d_input),
            bias=pair_bias,
            attn_mask=mask,
            key_padding_mask=None,
            inf=self.inf,
            attention_impl=self.attention_impl,
        )
        z1d = z1d_input + update
        mtb_input.z1d = z1d + self.transition_1d(z1d)
        return mtb_input


class CadenseDistLocalTriangularSelfAttention(LocalTriangularSelfAttention):
    """Current fast triangle block with the legacy biased transition."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transition_2d = LegacyTransition(self.d_2d, 4)
        nn.init.zeros_(self.transition_2d.linear_out.weight)


class CadenseDistENNBlock(ENNBlock):
    """ENN block using the legacy fixed-sequence logit representation."""

    def forward(self, mt: MultiTrackBlockInput) -> MultiTrackBlockInput:
        z1d = mt.z1d
        z2d = mt.z2d
        previous_bb_features = mt.f_bb
        pt = mt.p
        residue_type_logits = fixed_sequence_logits(pt.residue_type, dtype=pt.bb_frames.t.dtype)
        group_frames = pt.group_frames
        group_index = pt.topology.group_index
        residue_index = pt.topology.residue_index
        chain_index = pt.topology.chain_index
        global_frames, global_frames_mask = _average_global_frames(pt, residue_type_logits)
        batch_size, length = global_frames.batch_size[:2]
        global_frames = global_frames.reshape(batch_size, 6 * length)
        global_frames_mask = global_frames_mask.reshape(batch_size, 6 * length).type(z1d.dtype)

        global_features = self.global_frames_embedding(global_frames.r, residue_type_logits, z1d)
        bb_features, x_bb, bb_mask = self._checkpoint(
            self.sc2bb,
            global_features,
            global_frames.t,
            global_frames_mask,
        )

        if previous_bb_features is not None:
            bb_features = self.mix_f_bb(bb_features, previous_bb_features)
        else:
            bb_features = self.mix_f_bb(bb_features, global_features[:, ::6])

        x_com = group_frames.t
        src_bb, mask_edge_bb, geometry_bb, geometry_com = self.super_graph_generator(
            x_bb,
            bb_mask,
            x_com,
            chain_index,
            residue_index,
        )
        com_features = self.com_supernodes_embedding(group_index)
        z2d_collated = self._collate_2d(z2d, src_bb, mt.t)

        for layer_index in range(self.num_layers):
            com_features = self._checkpoint(
                self.enn_layers_com[layer_index],
                com_features,
                bb_features,
                bb_mask,
                geometry_com,
                None,
                group_index,
                None,
            )
            source_features = torch.cat([bb_features, com_features], dim=1)
            bb_features = self._checkpoint(
                self.enn_layers_bb[layer_index],
                bb_features,
                source_features,
                mask_edge_bb,
                geometry_bb,
                src_bb,
                None,
                z2d_collated,
            )

        return MultiTrackBlockInput(
            z0d=mt.z0d,
            z1d=z1d,
            z2d=z2d,
            f_bb=bb_features,
            f_com=com_features,
            p=pt,
            t=mt.t,
            batch_size=mt.batch_size,
        )


class CadenseDistScoreReadoutBlock(ScoreReadoutBlock):
    """Legacy 26-channel readout, discarding the fixed sequence's 21 channels."""

    def __init__(
        self,
        nc_s: int,
        nc_v: int,
        preconditioner: ScorePreconditioner | None = None,
        **kwargs,
    ):
        del kwargs
        super().__init__(nc_s=nc_s, nc_v=nc_v, preconditioner=preconditioner)
        self.linear_bb_scalar = nn.Linear(nc_s, 26, bias=False)

    def forward(
        self,
        mt: MultiTrackBlockInput,
        task: ModelingTask,
        **kwargs,
    ) -> tuple[MultiTrackBlockInput, ProteinBBTTangent]:
        scalar_bb = self.linear_bb_scalar(mt.f_bb.get_features(l=0))
        vector_bb = self.linear_bb_vector(mt.f_bb.get_features(l=1))
        vector_com = self.linear_com_vector(mt.f_com.get_features(l=1))
        vector_bb = self._inverse_rotate_bb_preds_by_group_frames(vector_bb, mt.p)

        out_x_bb = vector_bb[:, :, :, 0]
        out_r_bb = vector_bb[:, :, :, 1]
        out_torsions = scalar_bb[:, :, :5]
        out_x_com = vector_com[:, :, :, 0]
        out_r_com = vector_com[:, :, :, 1]

        dtype = out_x_bb.dtype
        bb_freedom = (~task.res_bb_keep_fixed.get_data()).to(dtype=dtype)[..., None]
        sc_freedom = (~task.res_sc_keep_fixed.get_data()).to(dtype=dtype)[..., None]
        out_x_bb = out_x_bb * bb_freedom
        out_r_bb = out_r_bb * bb_freedom
        out_torsions = out_torsions * sc_freedom

        group_index = mt.p.topology.group_index
        bb_mask = mt.p.bb_mask.to(dtype=out_x_bb.dtype)
        out_x_bb = _com_projection_bb(out_x_bb, bb_mask, group_index)
        out_x_com = _com_projection_com(out_x_com, bb_mask, group_index)

        predictions = ProteinBBTTangent(
            bb_frame_tangents=RigidTangent(out_x_bb, out_r_bb, batch_size=mt.p.batch_size),
            group_frame_tangents=RigidTangent(out_x_com, out_r_com, batch_size=mt.p.batch_size),
            torsion_tangents=out_torsions,
            batch_size=mt.p.batch_size,
        )
        if self.preconditioner is not None:
            predictions = self.preconditioner(mt, predictions, **kwargs)
        return mt, predictions
