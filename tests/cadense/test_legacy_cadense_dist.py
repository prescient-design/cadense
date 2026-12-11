from types import SimpleNamespace

import torch

from cadense import ModelingTask
from cadense.legacy import (
    CadenseDistAttentionPairBias,
    CadenseDistEmbedding1D,
    CadenseDistLocalTriangularSelfAttention,
    LegacyTransition,
    fixed_sequence_logits,
)


def test_fixed_sequence_logits_are_zero_mean_with_requested_probability():
    residue_type = torch.tensor([[0, 5, 20]])
    logits = fixed_sequence_logits(residue_type, target_probability=0.99)

    torch.testing.assert_close(logits.sum(dim=-1), torch.zeros_like(logits[..., 0]))
    probabilities = logits.softmax(dim=-1)
    selected = probabilities.gather(-1, residue_type.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(selected, torch.full_like(selected, 0.99))


def test_legacy_transition_retains_output_bias():
    transition = LegacyTransition(8, 4)
    assert transition.linear_out.bias is not None
    assert transition.state_dict()["linear_out.bias"].shape == (8,)


def test_cadense_dist_embedding_retains_logit_features():
    embedding = CadenseDistEmbedding1D(
        d1_out=12,
        noise_embedding_dim=3,
        use_plm_embedding=False,
        use_desired_at_interface=False,
    )
    state_dict = embedding.state_dict()

    assert state_dict["res_logits_noise_embed.weight"].shape == (5, 3)
    assert state_dict["linear_proj_1d.weight"].shape == (12, 34)


def test_cadense_dist_embedding_treats_missing_desired_interface_as_false():
    embedding = CadenseDistEmbedding1D(
        d1_out=12,
        noise_embedding_dim=3,
        use_plm_embedding=False,
        use_desired_at_interface=True,
    )
    protein = SimpleNamespace(
        residue_type=torch.tensor([[0, 1]]),
        bb_mask=torch.ones((1, 2), dtype=torch.bool),
    )
    aux = SimpleNamespace(
        res_confidence=None,
        res_desired_at_interface=None,
    )
    task = ModelingTask.from_shape(B=1, G=1, L=2, device=torch.device("cpu"))

    result = embedding(protein, aux, task)

    assert result.shape == (1, 2, 12)


def test_legacy_conditioning_blocks_retain_old_state_dict_names():
    attention = CadenseDistAttentionPairBias(
        d_hidden=4,
        d_1d=8,
        d_2d=6,
        d_3d=5,
        dropout=0.0,
    )
    attention_keys = set(attention.state_dict())
    assert "layernorm_1d.weight" in attention_keys
    assert "mha.linear_q.weight" in attention_keys
    assert "transition_1d.linear_out.bias" in attention_keys
    assert not any(key.startswith("conditioned_attention.") for key in attention_keys)

    triangle = CadenseDistLocalTriangularSelfAttention(
        d_2d_head_width=2,
        k=0,
        S=4,
        d_1d=8,
        d_2d=6,
        d_3d=5,
        dropout=0.0,
    )
    assert "transition_2d.linear_out.bias" in triangle.state_dict()
