from typing import Callable

import torch
from torch import nn

from cadense import ModelingAuxData, ModelingTask, ProteinBBT
from cadense.utils import nvtx_range

from ._embedding import MultiTrackEmbeddingMixer
from ._frozen_esm import FrozenESM2
from ._multitrack import MultiTrackSequential
from ._multitrack_io import MultiTrackBlockInput


class InputConditioner(nn.Module):
    def __init__(
        self,
        feature_embedding: Callable[..., MultiTrackEmbeddingMixer],
        conditioning_stack: Callable[..., MultiTrackSequential],
        num_conditioning_blocks: int,
        plm_model: Callable[..., nn.Module] | None = None,
        compile_conditioning_stack: bool = False,
        conditioning_stack_dtype=None,
        compile_kwargs: dict | None = None,
        regional_compilation: bool = False,
    ):
        """Input conditioner.

        Parameters
        ----------
        feature_embedding : Callable[..., MultiTrackEmbeddingMixer]
            Feature embedding.
        conditioning_stack : Callable[..., MultiTrackSequential]
        """
        super().__init__()
        self.feature_embedding = feature_embedding()

        if compile_conditioning_stack:
            if compile_kwargs is None:
                compile_kwargs = {"fullgraph": True, "mode": "max-autotune-no-cudagraphs"}
            if regional_compilation:
                self.conditioning_stack = nn.Sequential(
                    *[torch.compile(conditioning_stack(), **compile_kwargs) for _ in range(num_conditioning_blocks)]
                )
            else:
                self.conditioning_stack = torch.compile(
                    nn.Sequential(*[conditioning_stack() for _ in range(num_conditioning_blocks)]), **compile_kwargs
                )
        else:
            self.conditioning_stack = nn.Sequential(*[conditioning_stack() for _ in range(num_conditioning_blocks)])

        if conditioning_stack_dtype is not None:
            if isinstance(conditioning_stack_dtype, str):
                conditioning_stack_dtype = getattr(torch, conditioning_stack_dtype)
        else:
            conditioning_stack_dtype = torch.get_default_dtype()

        self.conditioning_stack_dtype = conditioning_stack_dtype

        self.conditioning_stack.to(dtype=self.conditioning_stack_dtype)

        if plm_model is not None:
            self.plm_model = plm_model()
            self.plm_model.requires_grad_(False)
            self.plm_model.half()
        else:
            self.plm_model = None

    def forward(
        self,
        pt: ProteinBBT,
        aux: ModelingAuxData,
        task: ModelingTask,
        uncropped_seqs: list[list[str]] | None = None,
    ) -> MultiTrackBlockInput:
        if self.plm_model is not None and uncropped_seqs is not None:
            with nvtx_range("InputConditioner.generate_plm_embeddings"):
                aux = self.generate_plm_embeddings(uncropped_seqs, aux, pt)

        with nvtx_range("InputConditioner.feature_embedding"):
            mt, mt_base = self.feature_embedding(pt, aux, task)

        with nvtx_range("InputConditioner.conditioning_stack"):
            if mt.z0d is not None:
                mt.z0d = mt.z0d.to(self.conditioning_stack_dtype)

            if mt.z2d is not None:
                mt.z1d = mt.z1d.to(self.conditioning_stack_dtype)

            if mt.z2d is not None:
                mt.z2d = mt.z2d.to(self.conditioning_stack_dtype)

            mt = self.conditioning_stack(mt)
        return mt, mt_base

    @torch.no_grad()
    def generate_plm_embeddings(
        self, uncropped_seqs: list[list[str]], aux: ModelingAuxData, pt: ProteinBBT
    ) -> ModelingAuxData:
        # NOTE: we don't cache embeddings since the stochasticity of the model
        # can contribute to diversity in the generated sequences
        B, L = pt.B, pt.L
        embeddings = []
        for i in range(B):
            masked_full_seq = uncropped_seqs[
                i
            ]  # list[str] of length L given by ModelingProblem.masked_full_sequences_given_design_task()

            # (possibly) cropped L-length tensors.
            # "L < K", or, at least, chain_index[mask].shape[0] < K.
            # it is possible that L is in fact larger than K, because
            # the ProteinBBT has been padded out to a longer length.
            mask = pt.padding_mask[i]  # True is good; use this instead of bb_mask
            chain_index = pt.topology.chain_index[i]  # same mask should be applied to chain_index
            # get unique chain index as appears in the sequence
            chain_index_unique = torch.unique_consecutive(chain_index[mask]).tolist()

            # Now we chop the full_seq tensor up using the list of chains
            # that remain following cropping
            es = []
            for ch_ind in chain_index_unique:
                # The chain indices possibly changed during cropping if one or more chains
                # we cropped out entirely
                orig_ch_ind = aux.starting_indices_for_cropped_chains.get_data()[i, ch_ind]
                start = aux.starting_seq_chain_boundaries.get_data()[i, orig_ch_ind, 0]
                stop = aux.starting_seq_chain_boundaries.get_data()[i, orig_ch_ind, 1]
                # Let's call the length of these strings K_c for chain c:
                # the uncropped length of each chain.
                seq = "".join(masked_full_seq[start:stop])

                # embed uncropped sequence

                if isinstance(self.plm_model, FrozenESM2):
                    e = self.plm_model.embed_sequence(seq)
                else:
                    self.plm_model._transform_fn._max_length = stop - start + 2
                    e = self.plm_model.sequences_to_latents([seq])[-1][:, 1:-1]

                # get the cropped-in elements of the embeddings for each chain
                ch_cropped_in = aux.full_seq_cropping_mask[i, start:stop]
                assert e.shape[1] == stop - start, "embedding and mask lengths mismatch"
                e = e[:, ch_cropped_in]

                es.append(e)  # [1, L_cropped_chain, emb_dim]
            e = torch.cat(es, dim=1)  # [1, L, emb_dim]
            del es
            # pad to length pt.L in dim 1
            if e.shape[1] < L:
                e = torch.cat([e, torch.zeros((1, L - e.shape[1], e.shape[2]), device=e.device)], dim=1)
            embeddings.append(e)
        aux.plm_embedding_1d = torch.cat(embeddings, dim=0)  # [B, L, emb_dim]

        return aux
