from typing import List, Optional, Union

import torch
from tensordict import tensorclass

from cadense.extern.openfold.np import residue_constants
from cadense.nn.functional import pad_sequence, pad_to_target_length
from cadense.utils import get_masked_chain_boundaries

from ._protein_bbt import ProteinBBT


@tensorclass
class ModelingTask:
    """Specifies for each type of DOF, 1) noise level and 2) keep_fixed information on a per-residue basis.

    The meaning behind the value of any particular level is imbued by the dynamics module.
    For instance, a noise level could correspond to null dynamics (i.e. no movement),
    or specific min/max sigmas of a geometric noise schedule for a variance-preserving process.
    `keep_fixed` variables are used to provide "do not move" directives to the dynamics module;
    this translates to zero diffusion and hence zero scores (modulo CoM projection affecting
    final scores for translational DoFs). A reasonable expectation is that all residues that
    belong to the same residue group will have the same noise level, regardless of the
    `keep_fixed` value. This is particularly relevant for translation DoFs that are
    projected to the zero-CoM subspace, and hence there is a coupling among the residues,
    which would make sense only if they share the same diffusion and drift parameters.

    B = number of problems in the batch
    G = max number of residue-group-center-of-masses
    K = the length of the full, uncropped sequence (K being the letter before L)
    L = the length of the sequence after cropping
    A = the number of amino acids; 21 for the foreseeable future

    batch_size: (B,) -- and not (B,L) because DOFs don't only belong to residues

    Attributes
    ----------
    resgrpcom_noise_levels: noise levels for the residue-group-center-of-masses
        these are typically the same within a batch, if zero CoM projection is used
        [int64][B, G]
    resgrpcom_keep_fixed: "keep fixed" for the residue-group-center-of-masses
        [bool][B, G]
    res_bb_noise_levels: noise levels for the backbone translation and rotation
        [int64][B, L]
    res_bb_keep_fixed: "keep fixed" for the backbone translation and rotation
        [bool][B, L]
    res_sc_noise_levels: noise levels for the torsion angles
        [int64][B, L]
    res_sc_keep_fixed: "keep fixed" for the torsion angles
        [bool][B, L]
    """

    # fmt: off
    resgrpcom_noise_levels:    torch.masked.MaskedTensor
    resgrpcom_keep_fixed:      torch.masked.MaskedTensor
    res_bb_noise_levels:       torch.masked.MaskedTensor
    res_bb_keep_fixed:         torch.masked.MaskedTensor
    res_sc_noise_levels:       torch.masked.MaskedTensor
    res_sc_keep_fixed:         torch.masked.MaskedTensor
    # fmt: on

    @property
    def B(self):
        return self.shape[0]

    @property
    def K(self):
        """Return the length of the uncropped sequence."""
        return self.aux.K

    @property
    def L(self):
        return self.res_bb_noise_levels.shape[1]

    @property
    def G(self):
        return self.resgrpcom_noise_levels.shape[1]

    @classmethod
    def from_shape(cls, B: int, G: int, L: int, device: torch.device):
        """Create an empty ModelingTask for a structure with the given sizes.

        Note: we start from the uncropped structure and therefore K == L
        """

        def _mall(x):
            return torch.masked.MaskedTensor(x, torch.ones(x.shape, dtype=torch.bool, device=x.device))

        return cls(
            resgrpcom_noise_levels=_mall(torch.zeros((B, G), dtype=torch.int64, device=device)),
            resgrpcom_keep_fixed=_mall(torch.ones((B, G), dtype=torch.bool, device=device)),
            res_bb_noise_levels=_mall(torch.zeros((B, L), dtype=torch.int64, device=device)),
            res_bb_keep_fixed=_mall(torch.ones((B, L), dtype=torch.bool, device=device)),
            res_sc_noise_levels=_mall(torch.zeros((B, L), dtype=torch.int64, device=device)),
            res_sc_keep_fixed=_mall(torch.ones((B, L), dtype=torch.bool, device=device)),
            batch_size=(B,),
        )

    @classmethod
    def from_protein_bbt(cls, p: ProteinBBT):
        B, G, L, device = p.B, p.G, p.L, p.device

        def _mall(x):
            return torch.masked.MaskedTensor(x, torch.ones(x.shape, dtype=torch.bool, device=x.device))

        def _mbb(x):
            """Use the bb_mask to set the mask for the given tensor."""
            if p.bb_mask.shape == x.shape:
                return torch.masked.MaskedTensor(x, p.bb_mask)
            else:
                assert len(x.shape) == len(p.bb_mask.shape) + 1
                return torch.masked.MaskedTensor(x, p.bb_mask.unsqueeze(-1).expand(x.shape))

        return cls(
            resgrpcom_noise_levels=_mall(torch.zeros((B, G), dtype=torch.int64, device=device)),
            resgrpcom_keep_fixed=_mall(torch.ones((B, G), dtype=torch.bool, device=device)),
            res_bb_noise_levels=_mbb(torch.zeros((B, L), dtype=torch.int64, device=device)),
            res_bb_keep_fixed=_mbb(torch.ones((B, L), dtype=torch.bool, device=device)),
            res_sc_noise_levels=_mbb(torch.zeros((B, L), dtype=torch.int64, device=device)),
            res_sc_keep_fixed=_mbb(torch.ones((B, L), dtype=torch.bool, device=device)),
            batch_size=(B,),
            device=device,
        )

    @classmethod
    def padded_concatenation(cls, tasks: List["ModelingTask"], max_seq_len: Optional[int] = None) -> "ModelingTask":
        max_G = max([task.G for task in tasks])
        max_L = max([task.L for task in tasks]) if max_seq_len is None else max_seq_len
        return cls(
            resgrpcom_noise_levels=pad_sequence([task.resgrpcom_noise_levels for task in tasks], max_G),
            resgrpcom_keep_fixed=pad_sequence([task.resgrpcom_keep_fixed for task in tasks], max_G),
            res_bb_noise_levels=pad_sequence([task.res_bb_noise_levels for task in tasks], max_L),
            res_bb_keep_fixed=pad_sequence([task.res_bb_keep_fixed for task in tasks], max_L),
            res_sc_noise_levels=pad_sequence([task.res_sc_noise_levels for task in tasks], max_L),
            res_sc_keep_fixed=pad_sequence([task.res_sc_keep_fixed for task in tasks], max_L),
            batch_size=(sum(task.B for task in tasks),),
            device=tasks[0].device,
        )

    def crop(self, orig_p: ProteinBBT, mask: torch.Tensor):
        """Crop a single ModelingTask to a smaller task.

        The only real complication here is if the number of groups changes.
        i.e. if we start out with two groups and we crop away the entirety
        of group 0 -- let's say if the antibody is group 1 and the antigen
        is group 0 and we decide to create an antibody-only modeling problem.
        (Now, the existing code puts the antibody as group 0 and the antigen
        as group 1, so this is not that plausible a scenario), then by
        cropping away the entirety of group 0, someone would have to renumber
        the group_index data in orig_p.topology during ProteinBBT cropping.
        Part of the job of this function is to re-count the number of groups
        in the newly cropped group_index tensor.
        """
        assert mask.shape == (1, self.L)
        cropped_group_ids, cropped_group_ids_mask = (
            orig_p.topology.group_index[mask],
            orig_p.padding_mask[mask],
        )
        actual_cropped_group_ids = cropped_group_ids[cropped_group_ids_mask]
        uniq_groups = torch.unique(actual_cropped_group_ids)
        uniq_groups_mask = torch.zeros(
            (
                1,
                self.G,
            ),
            dtype=torch.bool,
            device=self.device,
        )
        uniq_groups_mask[0, uniq_groups] = True

        return ModelingTask(
            resgrpcom_noise_levels=self.resgrpcom_noise_levels[uniq_groups_mask].unsqueeze(0),
            resgrpcom_keep_fixed=self.resgrpcom_keep_fixed[uniq_groups_mask].unsqueeze(0),
            res_bb_noise_levels=self.res_bb_noise_levels[mask].unsqueeze(0),
            res_bb_keep_fixed=self.res_bb_keep_fixed[mask].unsqueeze(0),
            res_sc_noise_levels=self.res_sc_noise_levels[mask].unsqueeze(0),
            res_sc_keep_fixed=self.res_sc_keep_fixed[mask].unsqueeze(0),
            batch_size=(1,),
            device=self.device,
        )


@tensorclass
class ModelingAuxData:
    """Class describing properties of the systems being modeled.

    The data this class contains describes additional data beyond
    the structure which is perhaps relevant for the model to learn
    or to rely on during training.

    B = number of problems in the batch
    C = max number of chains
    C' = the maximum original number of chains
    K = the length of the full, uncropped sequence
    L = the length of the (possibly cropped) sequence of what is
        being structurally modeled.
    C_plm_1d = the number of channels in the 1D embedding of
        protein language model; will vary depending on
        what PLM we employ
    C_plm_2d = the number of channels in the 2D embedding of
        protein language model; will vary depending on what
        PLM we employ

    batch_size: (B,)

    Attributes
    ----------
    full_starting_sequence: The original sequence before any cropping
        [int64][B, K]
    full_seq_cropping_mask: The set of original residues that remain
        after cropping; this allows us to create a mapping from cropped
        indices to original indices
    starting_seq_chain_boundaries: The beginning and one-past-the-end indices
        for each chain in the original sequence. This is needed because we
        process the embeddings on a chain-by-chain basis, so we will have to
        split the chain sequences and the indices inside ProteinBBT for chain
        boundaries reflects the _cropped_ structure.
        [int64][B, C', 2]
    starting_indices_for_cropped_chains: The mapping between the
        chain indices of the cropped structure and the chains that were present
        originally? We must track these incides to brace for the event when a
        chain is cropped out entirely.
        [B, C]
    species: integer representation of the species of origin for
        each chain.
        [int64][B, C]
    symmetry: Symmetry type in Schoenflies notation for each chain.
        From constants.stoichiometry.Stoichiometry Enum.
        [int64][B, C]
    stoichiometry: Integer representation of the symmetry for each chain.
        From constants.symmetry.Symmetry Enum.
        E.g. 2 for dimer, 3 for trimer, 4 for tetramer, etc.
        [int64][B, C]
    chain_lengths: the length of each chain in pre-cropped protein.
        [int64][B, C]
    res_confidence: how much confidence we should have in the ground-
        truth data for each residue in the system; this is a placehold
        data member and will likely be replaced with particular
        sources of confidence, such as EIDA.
        [float32][B, L]
    res_desired_at_interface: mask for residues that are desired to be
        at the interface
        [int64][B, L]
    plm_embedding_1d: if the embeddings for the system are to be calculated
        at the outset, e.g. in CDR rebuilding tasks, and held fixed
        during the course of the training or inference trajectory, then
        they can be stored here. The embedding should be carefully
        created to mask out any position that the ModelingTask allows
        sequence changes for so that there is no leakage of the ground-
        truth sequence into the embedding. The embedding should be
        in gathered form such that no further collation is necessary
        later in the model.
        [float32][B, L, C_plm_1d]
    plm_embedding_2d: same comment for above. [float32][B, L, L, C_plm_2d]
    """

    # fmt: off
    full_starting_sequence: torch.masked.MaskedTensor               # [int64][B, K]
    full_seq_cropping_mask: torch.BoolTensor                        # [int64][B, K]
    starting_seq_chain_boundaries: torch.masked.MaskedTensor        # [int64][B, C', 2]
    starting_indices_for_cropped_chains: torch.masked.MaskedTensor  # [int64][B, C']
    species: torch.masked.MaskedTensor                              # [int64][B, C]
    symmetry: torch.masked.MaskedTensor                             # [int64][B, C]
    stoichiometry: torch.masked.MaskedTensor                        # [int64][B, C]
    res_confidence: Optional[torch.masked.MaskedTensor]             # [float32][B, L]
    res_desired_at_interface: Optional[torch.masked.MaskedTensor]   # [int64][B, L]
    plm_embedding_1d: Optional[torch.masked.MaskedTensor] = None    # [float32][B, L, C_plm_1d]
    plm_embedding_2d: Optional[torch.masked.MaskedTensor] = None    # [float32][B, L, L, C_plm_2d]
    chain_lengths: Optional[torch.masked.MaskedTensor] = None       # [int64][B, C]
    # fmt: on

    @property
    def B(self):
        """Return the batch size."""
        return self.batch_size[0]

    @property
    def K(self):
        """Return the size of the uncropped sequence."""
        return self.full_starting_sequence.shape[1]

    @property
    def C(self):
        return self.species.shape[1]

    @property
    def Cprime(self):
        return self.starting_seq_chain_boundaries.shape[1]

    @classmethod
    def from_protein_bbt(cls, p: ProteinBBT):
        """Create a starting version of the ModelingAuxData taking its shape and data from a ProteinBBT.

        Note that we are assuming that this ProteinBBT is uncropped and that its sequence represents
        the sequence we want to hold on indefinitely for the sake of generating PLM embeddings.
        """

        def _mall(x):
            return torch.masked.MaskedTensor(x, torch.ones(x.shape, dtype=torch.bool, device=x.device))

        chain_boundaries = get_masked_chain_boundaries(p.topology.chain_index, p.padding_mask, ignore_mask=True)
        # compute chain lengths
        chain_lengths = torch.zeros((1, len(chain_boundaries[0])), dtype=torch.int64)
        for i, (st, en) in enumerate(chain_boundaries[0]):
            chain_lengths[0, i] = en - st
        chain_boundaries = torch.tensor(chain_boundaries, dtype=torch.int64, device=p.device)

        return cls(
            full_starting_sequence=_mall(p.residue_type.detach().clone()),
            full_seq_cropping_mask=torch.ones_like(p.residue_type, dtype=torch.bool),
            starting_seq_chain_boundaries=_mall(chain_boundaries),
            starting_indices_for_cropped_chains=_mall(torch.arange(p.C, dtype=torch.int64, device=p.device)).unsqueeze(
                0
            ),
            species=_mall(torch.zeros((p.B, p.C), dtype=torch.int64, device=p.device)),
            symmetry=_mall(torch.zeros((p.B, p.C), dtype=torch.int64, device=p.device)),
            stoichiometry=_mall(torch.zeros((p.B, p.C), dtype=torch.int64, device=p.device)),
            chain_lengths=_mall(chain_lengths),
            res_confidence=None,
            res_desired_at_interface=None,
            plm_embedding_1d=None,
            plm_embedding_2d=None,
            batch_size=(p.B,),
            device=p.device,
        )

    @classmethod
    def padded_concatenation(
        cls, auxs: List["ModelingAuxData"], max_seq_len: Optional[int] = None
    ) -> "ModelingAuxData":
        if len(auxs) > 0:
            for aux in auxs[1:]:
                assert auxs[0].device == aux.device
            device = auxs[0].device
        else:
            device = torch.device("cpu")  # concattenating 0 auxs? put it on the CPU I guess.

        def L(aux):
            for features in (aux.res_confidence, aux.res_desired_at_interface, aux.plm_embedding_1d, aux.plm_embedding_2d):
                if features is not None:
                    return features.shape[1]
            return 0

        max_C = max([aux.C for aux in auxs])
        max_Cprime = max([aux.Cprime for aux in auxs])
        max_K = max([aux.K for aux in auxs])
        max_L = max([L(aux) for aux in auxs]) if max_seq_len is None else max_seq_len

        Cplm1 = None
        if any([aux.plm_embedding_1d is not None for aux in auxs]):
            # All plm embeddings must have the same number of channels
            Cplm1 = max([aux.plm_embedding_1d.shape[2] for aux in auxs if aux.plm_embedding_1d is not None])
            assert all([aux.plm_embedding_1d.shape[2] == Cplm1 for aux in auxs if aux.plm_embedding_1d is not None])

        def pad_optional(attr, shape):
            if any([getattr(aux, attr) is not None for aux in auxs]):
                return pad_sequence(
                    [
                        getattr(aux, attr)
                        if getattr(aux, attr) is not None
                        else torch.zeros((aux.B,) + shape, dtype=torch.float32, device=aux.device)
                        for aux in auxs
                    ],
                    target_length=shape[0],
                )
            else:
                return None

        plm_embedding_2d = None
        reference = next((aux.plm_embedding_2d for aux in auxs if aux.plm_embedding_2d is not None), None)
        if reference is not None:
            channels = reference.shape[-1]
            padded = []
            for aux in auxs:
                pair = aux.plm_embedding_2d
                if pair is None:
                    pair = torch.zeros((aux.B, max_L, max_L, channels), dtype=reference.dtype, device=device)
                    if isinstance(reference, torch.masked.MaskedTensor):
                        pair = torch.masked.masked_tensor(pair, torch.zeros_like(pair, dtype=torch.bool))
                elif pair.shape[-1] != channels:
                    raise ValueError("Pair embeddings in a batch must have the same number of channels")
                else:
                    pair = pad_to_target_length(pair, target_length=max_L, dim=2)
                padded.append(pair)
            plm_embedding_2d = pad_sequence(padded, target_length=max_L)

        return cls(
            full_starting_sequence=pad_sequence([aux.full_starting_sequence for aux in auxs], max_K),
            full_seq_cropping_mask=pad_sequence([aux.full_seq_cropping_mask for aux in auxs], max_K),
            starting_seq_chain_boundaries=pad_sequence([aux.starting_seq_chain_boundaries for aux in auxs], max_Cprime),
            starting_indices_for_cropped_chains=pad_sequence(
                [aux.starting_indices_for_cropped_chains for aux in auxs], max_C
            ),
            species=pad_sequence([aux.species for aux in auxs], max_C),
            symmetry=pad_sequence([aux.symmetry for aux in auxs], max_C),
            stoichiometry=pad_sequence([aux.stoichiometry for aux in auxs], max_C),
            chain_lengths=pad_optional("chain_lengths", (max_C,)),
            res_confidence=pad_optional("res_confidence", (max_L,)),
            res_desired_at_interface=pad_optional("res_desired_at_interface", (max_L,)),
            # crop_mask=None,  # by the time we get to this point, cropping has already been done
            plm_embedding_1d=pad_optional("plm_embedding_1d", (max_L, Cplm1)),
            plm_embedding_2d=plm_embedding_2d,
            batch_size=(sum(aux.B for aux in auxs),),
            device=device,
        )

    def crop(self, orig_p: ProteinBBT, mask: torch.Tensor):
        """Crop a single (B=1) ModelingAuxData to a smaller one."""
        assert mask.shape == (1, orig_p.L)
        assert self.B == 1

        # preserve the full_seq_cropping_mask even under multiple croppings
        if self.K == orig_p.L:
            new_full_seq_cropping_mask = mask.detach().clone()
        else:
            orig_indices = torch.nonzero(self.full_seq_cropping_mask, as_tuple=False)
            assert orig_indices.shape[0] == orig_p.L
            new_res_indices = orig_indices[mask[0], 1]
            new_full_seq_cropping_mask = torch.zeros_like(self.full_seq_cropping_mask)
            new_full_seq_cropping_mask[0, new_res_indices] = True

        cropped_chain_index, cropped_chain_index_mask = (
            orig_p.topology.chain_index[mask],
            orig_p.padding_mask[mask],
        )
        actual_cropped_chain_index = cropped_chain_index[cropped_chain_index_mask]
        # note that uniq_chains accounts for the fact that some chains may be missing
        # after cropping
        uniq_chains = torch.unique(actual_cropped_chain_index)
        uniq_chains_mask = torch.zeros(
            (
                1,
                self.C,
            ),
            dtype=torch.bool,
            device=self.device,
        )
        uniq_chains_mask[0, uniq_chains] = True

        # update the mapping from the current chain indices to the original
        # chain indices
        new_starting_indices_for_cropped_chains = self.starting_indices_for_cropped_chains[uniq_chains_mask].unsqueeze(
            0
        )

        def L_cropped_or_none(attrname):
            """Cropping for attributes of shape [B, L, ...]."""
            attr = getattr(self, attrname)
            if attr is not None:
                return attr[mask].unsqueeze(0)
            else:
                return None

        if self.plm_embedding_2d is not None:
            mask0 = mask.squeeze()
            new_2d_plm = self.plm_embedding_2d[:, mask0][:, :, mask0]
        else:
            new_2d_plm = None

        new_chain_lengths = (
            self.chain_lengths[uniq_chains_mask].unsqueeze(0) if self.chain_lengths is not None else None
        )

        return ModelingAuxData(
            full_starting_sequence=self.full_starting_sequence.detach().clone(),
            full_seq_cropping_mask=new_full_seq_cropping_mask,
            starting_seq_chain_boundaries=self.starting_seq_chain_boundaries,  # invariant
            starting_indices_for_cropped_chains=new_starting_indices_for_cropped_chains,
            species=self.species[uniq_chains_mask].unsqueeze(0),
            symmetry=self.symmetry[uniq_chains_mask].unsqueeze(0),
            stoichiometry=self.stoichiometry[uniq_chains_mask].unsqueeze(0),
            res_confidence=L_cropped_or_none("res_confidence"),
            res_desired_at_interface=L_cropped_or_none("res_desired_at_interface"),
            plm_embedding_1d=L_cropped_or_none("plm_embedding_1d"),
            plm_embedding_2d=new_2d_plm,
            chain_lengths=new_chain_lengths,
            batch_size=(1,),
            device=self.device,
        )


@tensorclass
class ModelingProblem:
    """Class describing a problem that the network is being asked to solve.

    B = number of problems in the batch

    batch_size: (B,)

    p: The ground-truth protein sequences and conformations that we are asking
        the network to predict during training / the starting point protein structures
        we are asking the network to work from during inference
    task: The degrees of freedom that the network is allowed to modify to recover
        the ground truth.
    aux: The extra properties of the ground-truth data that the network may be given.

    """

    # fmt: off
    p: ProteinBBT
    task: ModelingTask
    aux: ModelingAuxData
    # fmt: on

    @classmethod
    def from_protein_bbt(cls, p: ProteinBBT):
        return cls(
            p=p,
            task=ModelingTask.from_protein_bbt(p),
            aux=ModelingAuxData.from_protein_bbt(p),
            batch_size=(p.B,),
        )

    @classmethod
    def padded_concatenation(cls, mps: List["ModelingProblem"], max_seq_len: Optional[int] = None):
        """Concatenate a list of ModelingProblems into a single ModelingProblem.

        Parameters
        ----------
        mps : List[ModelingProblem]
            The list of ModelingProblems to concatenate.
        max_seq_len : Optional[int], optional
            If provided, the length L that should be padded to, which must be at least as large
            as the largest L in the list of ModelingProblems. If not provided, the largest L
            from the input ModelingProblems will be used.
        """
        if max_seq_len is None:
            max_seq_len = max([mp.p.L for mp in mps])
        p = pad_sequence([mp.p for mp in mps], max_seq_len)

        task = ModelingTask.padded_concatenation([mp.task for mp in mps], max_seq_len)
        aux = ModelingAuxData.padded_concatenation([mp.aux for mp in mps], max_seq_len)
        return cls(p=p, task=task, aux=aux, batch_size=(sum(mp.batch_size[0] for mp in mps),))

    @property
    def B(self):
        """The batch size."""
        return self.batch_size[0]

    @property
    def L(self):
        """The (maximum) sequence length (of all proteins in the batch)."""
        return self.p.L

    @property
    def G(self):
        """The (maximum) number of residue-group center-of-masses (of all proteins in the batch)."""
        return self.task.G

    @property
    def C(self):
        """The (maximum) number of chains (of all proteins in the batch)."""
        return self.aux.C

    def crop(self, mask: torch.Tensor):
        """Return a smaller version of the original ModelingTask.

        If an entire chain or an entire CoM group is cropped away,
        then the ProteinBBT needs to be renumbered. ProteinBBT's
        crop method does exactly that.
        """
        assert mask.shape == (1, self.L)
        return ModelingProblem(
            p=self.p.crop(mask),
            task=self.task.crop(self.p, mask),
            aux=self.aux.crop(self.p, mask),
            batch_size=(1,),
        )

    def full_sequences_as_strings(self) -> list[list[str]]:
        """Return list[list[str]] for the full sequences with padding removed (no masking/design)."""
        full = self.aux.full_starting_sequence.get_data().cpu()   # [B, K] ints
        mask = self.aux.full_starting_sequence.get_mask().cpu()   # [B, K] bool
        seqs = [
            [
                residue_constants.restypes_with_x[int(s)] if bool(m) else ""
                for s, m in zip(full[i], mask[i])
            ]
            for i in range(self.B)
        ]
        return seqs

    def masked_full_sequences_given_design_task(self) -> list[list[str]]:
        """Return a list of lists of strings for the full sequences with "<mask>" at every designable position."""
        masked_full_seq = self.aux.full_starting_sequence.get_data().detach().clone()  # [B, K]
        masked_full_seq_mask = self.aux.full_starting_sequence.get_mask().cpu()  # [B, K]

        # indices into [B, K] full sequence
        cropped_pos = torch.nonzero(self.aux.full_seq_cropping_mask, as_tuple=False)  # [Nres_total, 2]

        # cropped_pos we get from full_seq data should match number of residues in cropped protein
        assert cropped_pos.shape == (self.p.padding_mask.sum(), 2)

        designable_pos = torch.logical_and(
            ~self.task.res_logits_keep_fixed.get_data(), self.task.res_logits_keep_fixed.get_mask()
        )[self.p.padding_mask]  # [Nres_total,]

        # indices into the [B, K] full sequence
        cropped_designable_pos = cropped_pos[designable_pos]

        masked_full_seq[cropped_designable_pos[:, 0], cropped_designable_pos[:, 1]] = -1
        masked_full_seq = masked_full_seq.cpu()
        seqs = [
            [
                residue_constants.restypes_with_x[s] if m and s >= 0 else ("<mask>" if m else "")
                for s, m in zip(
                    masked_full_seq[i], masked_full_seq_mask[i]
                )  # need to iterate through the full sequence
            ]
            for i in range(self.B)
        ]

        return seqs


class ProtAndAnns:
    """Class representing a ProteinBBT and a dictionary of annotations.

    Essentially a tuple, but not something torch_geometric will try to
    iterate across; 1 data element.
    """

    def __init__(self, protein: ProteinBBT, annotations: dict):
        self.protein = protein
        self.annotations = annotations

    def to(self, *args, **kwargs):
        return ProtAndAnns(self.protein.to(*args, **kwargs), self.annotations)


class MPAnnT:
    """Class representing a ModelingProblem, a dictionary of annotations (or a list of such dictionaries), and a timestep vector.

    Essentially a tuple, but not something torch_geometric will try to iterate across; 1 data element / 1 batch of data elements.
    """

    def __init__(self, mp: ModelingProblem, annotations: Union[dict, List[dict]], timestep: torch.Tensor):
        self.mp = mp
        self.annotations = annotations
        self.timestep = timestep

    def to(self, *args, **kwargs):
        return MPAnnT(self.mp.to(*args, **kwargs), self.annotations, self.timestep.to(*args, **kwargs))
