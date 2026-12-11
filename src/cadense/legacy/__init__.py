"""Compatibility components for checkpoints produced by pre-Cadense code."""

from ._cadense_dist import (
    CadenseDistAttentionPairBias,
    CadenseDistDiffusionConditioner,
    CadenseDistEmbedding1D,
    CadenseDistENNBlock,
    CadenseDistLocalTriangularSelfAttention,
    CadenseDistScoreReadoutBlock,
    LegacyTransition,
    fixed_sequence_logits,
)
