# type: ignore
import os
from functools import cached_property
from numbers import Number
from typing import Callable, Optional, TypeVar

import Bio
import einops
import mdtraj
import optree
import torch
from jaxtyping import Bool, Float, Int64, Shaped, jaxtyped
from tensordict import tensorclass
from torch import Tensor
import torch.nn.functional as F

from cadense.io import chain_id_to_int, int_to_chain_id
from cadense.utils import batched_add, batched_multiply, pytree_scatter, scatter, tensorclass_register_optree_node

from ._bbt_utils import (
    backbone_positions_to_frames,
    bbt_to_global_frames,
    global_frames_to_atom_wide,
    make_com_rigids,
    res_type_tensor_to_string,
    residue_type_to_ideal_torsions_mask,
)
from ._residue_array import (
    ResidueArray,
)
from ._rigid import Rigid, RigidTangent, RigidTangentCoefficient

if os.getenv("cadense_DISABLE_BEARTYPE", None) is not None:
    typechecker = None
else:
    from beartype import beartype as typechecker


@tensorclass_register_optree_node
@tensorclass
class ProteinTopology:
    """Class holding the residue, chain, and group indices.

    NOTE: The masks of these tensors do not account for missing residues.
    """

    residue_index: Int64[Tensor, "*B L"]
    chain_index: Int64[Tensor, "*B L"]
    group_index: Int64[Tensor, "*B L"]

    # compat
    @property
    def group_index_unmasked(self):
        return self.group_index

    @jaxtyped(typechecker=typechecker)
    @classmethod
    def from_residue_array(cls, p: Shaped[ResidueArray, "B L"], chain_id_to_group: list[dict[str, int]]):
        # make sure we assign a group to every present chain
        for a, b in zip(chain_id_to_group, p.chain_id_list):
            assert set(a.keys()) == set(b)

        group_index = make_group_index(p.chain_id, chain_id_to_group=chain_id_to_group)

        return cls(
            residue_index=p.residue_index,
            chain_index=p.chain_index,
            group_index=group_index,
            batch_size=p.batch_size,
            device=p.residue_index.device,
        )

    @cached_property
    def G(self):
        """Return the (maximum) number of residue-group-center-of-masses."""
        return torch.max(self.group_index) + 1

    @cached_property
    def C(self):
        """Return the (maximum) number of chains."""
        return torch.max(self.chain_index) + 1

    def crop(self, mask):
        assert self.shape[0] == 1
        if mask.ndim == 2:
            mask = mask.squeeze(0)
        new_chain_index = self.chain_index[:, mask]
        uniq_chains = torch.unique(new_chain_index)
        if self.C != uniq_chains.shape[0]:
            # then we have to renumber the chains
            chain_remapping = torch.zeros(self.C, dtype=torch.int64)
            chain_remapping[uniq_chains] = torch.arange(uniq_chains.shape[0], dtype=torch.int64)
            new_chain_index = chain_remapping[new_chain_index]

        new_group_index = self.group_index[:, mask]
        uniq_groups = torch.unique(new_group_index)
        if self.G != uniq_groups.shape[0]:
            group_remapping = torch.zeros(self.G, dtype=torch.int64)
            group_remapping[uniq_groups] = torch.arange(uniq_groups.shape[0], dtype=torch.int64)
            new_group_index = group_remapping[new_group_index]

        return ProteinTopology(
            residue_index=self.residue_index[:, mask],
            chain_index=new_chain_index,
            group_index=new_group_index,
            batch_size=new_chain_index.shape,
        )


@tensorclass_register_optree_node
@tensorclass
class ProteinMeta:
    """Class holding the chain, residue, and insertion codes names given by the experimentalist.

    The chain and insertion-code tensors hold the alphanumeric values given by their
    integer ASCII codes. E.g. chain "A" is 65, chain "H" is 72, etc.
    """

    chain_id: Int64[Tensor, "*B L"]
    author_seq_id: Int64[Tensor, "*B L"]
    author_ins_code: Int64[Tensor, "*B L"]

    @jaxtyped(typechecker=typechecker)
    @classmethod
    def from_residue_array(cls, p: Shaped[ResidueArray, "*B L"]):
        return cls(
            chain_id=p.chain_id,
            author_seq_id=p.author_seq_id,
            author_ins_code=p.author_ins_code,
            batch_size=p.batch_size,
            device=p.residue_index.device,
        )


@tensorclass_register_optree_node
@tensorclass
class ProteinBBT:
    """A class representing the internal DOFs of B systems of proteins.

    The ProteinBBT represents each residue as a set of backbone rigid-body
    transformations (BB) and a set of internal torsions (T) for its
    side chain (thus BBT). It also groups collections of residues
    together -- usually whole chains or sets of chains -- to be transformed
    as rigid bodies. This describes a (shallow) kinematic tree where the
    first descendants of the root are the rigid-body transforms of the
    group (chain) center-of-masses and the second descendants are the rigid-
    body transforms of the residues from those center of masses.

    The ProteinBBT object holds a batch of systems, and each system
    may have a different size. It marks which residues are present or absent
    with masks, e.g. bb_mask, and (redundantly) the masks that are carried
    alongside some of the MaskedTensor data members of ProteinBBT's members
    and its members' members (e.g. ProteinTopology's residue_index).

    The ProteinBBT object uses cached_properties to construct derived data
    such as the cartesian coordinates of its atoms. These cached_properties
    will correctly hold gradient information for autograd as long as each
    ProteinBBT object is used only once: their data members cannot be replaced
    (e.g. p.bb_frames = new_frames) and they cannot be written to
    (e.g. p.bb_frames.t[0,:10] = zeros((1,10))). That is, if you want to represent
    a ProteinBBT with a different set of internal degrees of freedom than the one
    you currently have, you must create an entirely new ProteinBBT object. This
    is the Kleenex model: use a ProteinBBT object once and then throw it away.

    An upshot of the Kleenex model is that, since the data members of a
    ProteinBBT object will never be modified, it is safe to share a single
    data member across multiple ProteinBBT objects. E.g., someone modeling
    a ProteinBBT will likely have many ProteinBBTs that all represent the
    same molecular system, and this person may share a single ProteinTopology
    object between all of them. To construct a new ProteinBBT object replacing
    only some of its data members, use the "evolve" method. (HT: attrs)
    """

    topology: Shaped[ProteinTopology, "*B L"]
    meta: Shaped[ProteinMeta, "*B L"]
    residue_type: Int64[Tensor, "*B L"]
    padding_mask: Bool[Tensor, "*B L"]
    bb_frames: Shaped[Rigid, "*B L"]
    bb_mask: Bool[Tensor, "*B L"]
    group_frames: Shaped[Rigid, "*B L"]
    torsions: Float[Tensor, "*B L 5"]
    torsions_mask: Bool[Tensor, "*B L 5"]

    def get_group_frames_dense(self, max_num_groups=None) -> tuple[Rigid, torch.BoolTensor]:
        return _get_group_frames_dense(
            self.group_frames, self.topology.group_index, bb_mask=self.bb_mask, max_num_groups=max_num_groups
        )

    def set_group_frames_dense(self, group_frames_dense: Rigid):
        group_index_unmasked = self.topology.group_index_unmasked
        group_frames = torch.gather(group_frames_dense, dim=1, index=group_index_unmasked)

        self.set("group_frames", group_frames)

    @classmethod
    def from_bcif(cls, filepath_or_buffer, chain_id_to_group: Optional[dict[str, int]] = None, **kwargs):
        p = ResidueArray.from_bcif(filepath_or_buffer, **kwargs)
        return cls.from_residue_array(p, chain_id_to_group=chain_id_to_group)

    @classmethod
    def from_mmcif(cls, filepath_or_buffer, chain_id_to_group: Optional[dict[str, int]] = None, **kwargs):
        p = ResidueArray.from_mmcif(filepath_or_buffer, **kwargs)
        return cls.from_residue_array(p, chain_id_to_group=chain_id_to_group)

    @classmethod
    def from_pdb(cls, filepath_or_buffer, chain_id_to_group: Optional[dict[str, int]] = None, **kwargs):
        p = ResidueArray.from_pdb(filepath_or_buffer, **kwargs)
        return cls.from_residue_array(p, chain_id_to_group=chain_id_to_group)

    @classmethod
    def from_pdb_gz(cls, filepath_or_buffer, chain_id_to_group: Optional[dict[str, int]] = None, **kwargs):
        p = ResidueArray.from_pdb_gz(filepath_or_buffer, **kwargs)
        return cls.from_residue_array(p, chain_id_to_group=chain_id_to_group)

    @classmethod
    def from_chain_sequences(
        cls, chain_sequences: dict[str, str], chain_id_to_group: Optional[dict[str, int]] = None, **kwargs
    ):
        """Build a ProteinBBT from sequences alone, with idealized backbone geometry.

        No structure file is read; every canonical residue gets ideal backbone atoms so that
        `bb_mask` is True. Sampling replaces the frames with noise, so absolute placement is
        irrelevant. Reuses the tested `from_residue_array` path for frames/topology/torsions.
        """
        ra = ResidueArray.from_chain_sequences(chain_sequences, idealize_backbone=True, **kwargs)
        p = cls.from_residue_array(ra, chain_id_to_group=chain_id_to_group)

        # The idealized ResidueArray carries only backbone atoms, so `to_local_torsions` leaves
        # sidechain (and psi/O) torsions masked -> the model would emit a backbone-only structure.
        # Restore the ideal per-residue-type torsion mask (gated by bb_mask) so all valid torsions
        # are generated, and zero the (now meaningless) torsion values.
        ideal_torsions_mask = residue_type_to_ideal_torsions_mask(p.residue_type.clamp(max=19))
        p.torsions_mask = ideal_torsions_mask & p.bb_mask.unsqueeze(-1)
        p.torsions = torch.zeros_like(p.torsions)
        return p

    @jaxtyped(typechecker=typechecker)
    @classmethod
    def from_residue_array(
        cls,
        p: Shaped[ResidueArray, "*B L"],
        chain_id_to_group: dict[str, int] | list[dict[str, int]] | None = None,
        target_length: int | None = None,
    ):
        if p.ndim == 1:
            p = p[None]

        assert p.ndim == 2

        B = p.shape[0]

        if chain_id_to_group is None:
            chain_id_to_group = [{c: 0 for c in l} for l in p.chain_id_list]
        elif isinstance(chain_id_to_group, dict):
            chain_id_to_group = [chain_id_to_group] * B

        assert len(chain_id_to_group) == B

        # every chain must be assigned to a group
        # so crop to only chains in chain_id_to_group
        mask = p.chain_mask([list(d.keys()) for d in chain_id_to_group])
        p = p.crop(mask, target_length=target_length)

        topology = ProteinTopology.from_residue_array(p, chain_id_to_group=chain_id_to_group)
        meta = ProteinMeta.from_residue_array(p)

        backbone_positions = torch.masked.as_masked_tensor(
            p.xyz_atom_wide[..., :4, :], einops.repeat(p.atom_wide_mask[..., :4], "... -> ... 3")
        )
        bb_frames, bb_mask = backbone_positions_to_frames(p.residue_type, backbone_positions)

        bb_frames_com, com_frames = make_com_rigids(
            bb_frames, topology.group_index, weights=bb_mask.to(bb_frames.t.dtype)
        )
        bb_frames.r = bb_frames.r * bb_mask[..., None, None]
        bb_frames_com.t = bb_frames_com.t * bb_mask[..., None]
        bb_frames_com.r = bb_frames_com.r * bb_mask[..., None, None]

        torsions, torsions_mask = p.to_local_torsions()

        return cls(
            topology=topology,
            meta=meta,
            residue_type=p.residue_type,
            padding_mask=p.padding_mask,
            bb_frames=bb_frames_com,
            bb_mask=bb_mask,
            group_frames=com_frames,
            torsions=torsions,
            torsions_mask=torsions_mask,
            batch_size=p.batch_size,
            device=p.residue_type.device,
        )

    @cached_property # TODO will this cause issues with autograd?
    def global_frames(self) -> tuple[Rigid, torch.Tensor]:
        global_frames, global_frames_mask = bbt_to_global_frames(
            residue_type=self.residue_type,
            bb_frames=self.bb_frames,
            bb_mask=self.bb_mask,
            group_frames=self.group_frames,
            torsions=self.torsions,
            torsions_mask=self.torsions_mask,
        )
        if global_frames.t.requires_grad:
            global_frames.t.retain_grad()
        return global_frames, global_frames_mask

    @cached_property
    def bbt_xyz_atom_wide(self) -> tuple[torch.Tensor, torch.BoolTensor]:
        global_frames, global_frames_mask = self.global_frames
        return global_frames_to_atom_wide(self.residue_type, global_frames, global_frames_mask)

    def to_residue_array(self) -> ResidueArray:
        xyz_atom_wide, atom_wide_mask = self.bbt_xyz_atom_wide

        atom_wide_mask = atom_wide_mask.all(dim=-1)

        occupancies = None
        b_factors = None

        return ResidueArray(
            residue_type=self.residue_type,
            residue_index=self.topology.residue_index,
            chain_id=self.meta.chain_id,
            chain_index=self.topology.chain_index,
            padding_mask=self.padding_mask,
            xyz_atom_wide=xyz_atom_wide,
            atom_wide_mask=atom_wide_mask,
            author_seq_id=self.meta.author_seq_id,
            author_ins_code=self.meta.author_ins_code,
            occupancies=occupancies,
            b_factors=b_factors,
            batch_size=self.batch_size,
            device=self.device,
        )

    @property
    def chain_id_list(self) -> list[str] | list[list[str]]:
        if self.ndim == 1:
            return [
                int_to_chain_id(c) for c in torch.unique_consecutive(self.meta.chain_id[self.padding_mask]).tolist()
            ]
        elif self.ndim == 2:
            return [
                [int_to_chain_id(c) for c in torch.unique_consecutive(b[m]).tolist()]
                for b, m in zip(self.meta.chain_id, self.padding_mask)
            ]
        raise RuntimeError(f"Only one batch dimension is supported {self.meta.chain_id.shape=}")

    @property
    def sequence_by_chain(self) -> list[dict[str, str]]:
        """Return the sequences of each chains for each batch."""
        chain_ids = self.chain_id_list

        def _sequences_for_batch(batch: int):
            seq = self.residue_type[batch]
            return {
                c: res_type_tensor_to_string(
                    seq[(self.meta.chain_id[batch] == chain_id_to_int(c)) & (self.padding_mask[batch])]
                )
                for c in chain_ids[batch]
            }

        return [_sequences_for_batch(batch) for batch in range(self.shape[0])]

    @property
    def sequence(self) -> list[str]:
        """Return the sequence of the possibly-cropped structure(s) of length (at most) L.

        Note that the full sequence for the uncropped structure may be obtained from
        the ModelingProblemAux that corresponds to this ProteinBBT.
        """
        return [
            res_type_tensor_to_string(self.residue_type[batch][self.padding_mask[batch]])
            for batch in range(self.shape[0])
        ]

    @property
    def residue_type_logits(self) -> torch.masked.MaskedTensor:
        """
        Default logits derived from the known sequence.
        Returns a [B, L, 21] MaskedTensor aligned to bb_mask.
        """
        # [B, L] ints in 0..20 (treat unknown as X=20; clamp to avoid negatives)
        restypes = self.residue_type.clamp_min(0)

        # one-hot then convert to logits
        onehot = F.one_hot(restypes, num_classes=21).float()  # [B, L, 21]
        scale = 8.0  # 8–12 yields a confident but not infinite distribution
        logits = (onehot * scale) - ((1.0 - onehot) * scale)

        # mask where residues are invalid
        bb_mask_3d = self.bb_mask.unsqueeze(-1).expand_as(logits)
        return torch.masked.MaskedTensor(logits, bb_mask_3d)

    @property
    def B(self):
        """Return the batch size."""
        return self.shape[0]

    @property
    def L(self):
        """Return the (maximum) number of residues (length of the possibly-cropped sequence)."""
        return self.shape[1]

    @property
    def G(self):
        """Return the (maximum) number of residue-group-center-of-masses."""
        return self.topology.G

    @property
    def C(self):
        """Return the (maximum) number of chains."""
        return self.topology.C

    @property
    def backbone_dihedrals(self) -> tuple[torch.Tensor, torch.BoolTensor]:
        """Compute the backbone dihedral angles phi, psi, and omega."""
        return self.to_residue_array().to_backbone_dihedrals()

    def to_pdb_string(self) -> list[str]:
        assert self.ndim == 2
        return self.to_residue_array().to_pdb_string()

    def to_bio_structure(self) -> list["Bio.PDB.Structure.Structure"]:
        assert self.ndim == 2
        return [p.to_biopython_structure() for p in self.to_residue_array()]

    def to_ground_truth_bio_structure(self) -> list["Bio.PDB.Structure.Structure"]:
        assert self.ndim == 2
        return [p.to_biopython_structure() for p in self.to_ground_truth_residue_array()]

    def to_trajectory(self) -> mdtraj.Trajectory:
        assert self.ndim == 2
        return self.to_residue_array().to_trajectory()

    def evolve(
        self: "ProteinBBT",
        *,
        topology: Optional[ProteinTopology] = None,
        meta: Optional[ProteinMeta] = None,
        residue_type: Optional[torch.masked.MaskedTensor] = None,
        padding_mask: Optional[torch.BoolTensor] = None,
        bb_frames: Optional[Rigid] = None,
        bb_mask: Optional[torch.Tensor] = None,
        group_frames: Optional[Rigid] = None,
        torsions: Optional[torch.masked.MaskedTensor] = None,
        torsions_mask: Optional[torch.BoolTensor] = None,
    ):
        """Construct a new ProteinBBT object shallowly copying data from self, unless provided as input.

        The Kleenex model for using ProteinBBT requires that we regularly discard existing
        ProteinBBT objects in preference for newly created ones. The newly created
        objects will not hold the cached_properties of the previous ones, and so when
        we ask for their coordinates or their tmol energies, we will compute them from
        the new values of the internal degrees of freedom. We can thus use ProteinBBT's
        cached_properties in autograd efficiently, without recomputing Cartesian coordinates
        unnecessarily, and without having to anticipate which cached_properties we will need
        and to create them and pass them around to the functions that might need them.

        This "evolve" method will construct a new ProteinBBT object replacing only the
        attributes that are provided as input. The other attributes will be (shallowly)
        copied out of the current ProteinBBT object.
        """
        locals_ = locals()  # necessary for lambda capture

        return ProteinBBT(
            **{
                x: locals_[x] if locals_[x] is not None else getattr(self, x)
                for x in [
                    "topology",
                    "meta",
                    "residue_type",
                    "padding_mask",
                    "bb_frames",
                    "bb_mask",
                    "group_frames",
                    "torsions",
                    "torsions_mask",
                ]
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    def crop(self, mask):
        """Crop a ProteinBBT object using a given mask, returning a new object.

        This function must be called instead of masking directly. When cropping a
        ProteinBBT, if you should remove one of the CoM groups, or one of the chains,
        the those groups and chains have to be renumbered. This function ensures
        that the ProteinTopology's crop() method is called which will handle that
        logic.
        """
        if mask.ndim == 2:
            mask = mask.squeeze(0)
        # take the new shape from the masked version of bb_frames
        new_bb_frames = self.bb_frames[:, mask]
        return ProteinBBT(
            topology=self.topology.crop(mask),
            meta=self.meta[:, mask],
            residue_type=self.residue_type[:, mask],
            padding_mask=self.padding_mask[:, mask],
            bb_frames=new_bb_frames,
            bb_mask=self.bb_mask[:, mask],
            group_frames=self.group_frames[:, mask],
            torsions=self.torsions[:, mask],
            torsions_mask=self.torsions_mask[:, mask],
            batch_size=new_bb_frames.shape[0:2],
            device=self.device,
        )

    def align_to(
        self,
        target: "ProteinBBT",
        residue_selector: Callable[["ProteinBBT"], Tensor] | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
    ):
        """Align ProteinBBT to another target ProteinBBT.

        Parameters
        ----------
        target: ProteinBBT, "B,L"
            ProteinBBT to align to

        residue_selector: Callable[["ProteinBBT"], Tensor] | None = None
            Function that takes a [B, L] `ProteinBBT` and returns a
            [B, L] bool Tensor representing selected residues.
            If `None` selects all residues.

        atom_wide_indices: list[int] | None = None
            Indices of atoms to use in atom_wide representation.
            If `None` defaults to [1] which corresponds to [CA].

        annotations: dict | None = None
            Annotations that are passed to residue selector.

        Returns
        -------
        output: ProteinBBT
            New ProteinBBT object aligned to target.
            The object is a shallow copy constructed using the evolve method.
            The alignment is applied by modification of group_frames.
        """
        T = self.to_residue_array().kabsch(
            target.to_residue_array(),
            residue_selector=residue_selector,
            atom_wide_indices=atom_wide_indices,
            annotations=annotations,
        )
        output = self.evolve(group_frames=T.compose(self.group_frames))
        return output

    def rmsd(
        self,
        target: "ProteinBBT",
        residue_selector: Callable | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
        align: bool = False,
    ):
        """Compute RMSD of this ProteinBBT to another target ProteinBBT.

        Parameters
        ----------
        target: ProteinBBT
            ProteinBBT to align to

        residue_selector: Callable[["ProteinBBT"], Tensor] | None = None
            Function that takes a [B, L] `ProteinBBT` and returns a
            [B, L] bool Tensor representing selected residues.
            If `None` selects all residues.

        atom_wide_indices: list[int] | None = None
            Indices of atoms to use in atom_wide representation.
            If `None` defaults to [1] which corresponds to [CA].

        annotations: dict | None = None
            Annotations that are passed to residue selector

        align: bool = False
            Align before computing RMSD

        Returns
        -------
        rmsd: Float[Tensor, "B"]
        """
        return self.to_residue_array().rmsd(
            target.to_residue_array(),
            residue_selector=residue_selector,
            atom_wide_indices=atom_wide_indices,
            annotations=annotations,
            align=align,
        )

    def kabsch(
        self,
        target: "ProteinBBT",
        residue_selector: Callable[["ResidueArray"], Tensor] | None = None,
        atom_wide_indices: list[int] | None = None,
        annotations=None,
    ) -> Rigid:
        return self.to_residue_array().kabsch(
            target.to_residue_array(),
            residue_selector=residue_selector,
            atom_wide_indices=atom_wide_indices,
            annotations=annotations,
        )

    def get_group_frames_dense(self, max_num_groups=None) -> tuple[Rigid, torch.BoolTensor]:
        """Get a dense representation of the group frames.

        We have group_frames in `[B, L]`, masked with `bb_mask`.
        We return a `[B, G]`-shaped representation, along with a `[B, G]`-shaped mask.

        Parameters
        ----------
        max_num_groups, optional
        """
        return _get_group_frames_dense(
            self.group_frames, self.topology.group_index, bb_mask=self.bb_mask, max_num_groups=max_num_groups
        )

    def set_group_frames_dense(self, group_frames_dense: Rigid):
        group_index_unmasked = self.topology.group_index * self.bb_mask
        group_frames = torch.gather(group_frames_dense, dim=1, index=group_index_unmasked)

        self.set("group_frames", group_frames)


@tensorclass_register_optree_node
@tensorclass
class ProteinBBTTangent:
    # NOTE: In principle we could add mask fields here, e.g. `bb_mask`, but right now we always
    # work in the context of a `ProteinBBT` from which we can get the mask, e.g. in the
    # loss computation we multiply by the mask taken from the ground truth protein. Torn on
    # whether to add masking here but I don't think it's necessary?
    bb_frame_tangents: RigidTangent
    group_frame_tangents: RigidTangent
    torsion_tangents: torch.Tensor  # [..., 5]

    def get_group_frame_tangents_dense(
        self, group_index: torch.masked.MaskedTensor, bb_mask: torch.BoolTensor, max_num_groups=None
    ) -> tuple[RigidTangent, torch.BoolTensor]:
        return _get_group_frames_dense(
            self.group_frame_tangents, group_index, bb_mask=bb_mask, max_num_groups=max_num_groups
        )

    @staticmethod
    def from_dense_group_frames(
        *,
        bb_frame_tangents: RigidTangent,
        group_frame_tangents_dense: RigidTangent,
        torsion_tangents: torch.Tensor,
        group_index: torch.Tensor,
        batch_size: torch.Size,
    ) -> "ProteinBBTTangent":
        B, G = group_frame_tangents_dense.shape

        # FIXME
        assert group_index.max().item() < G, f"{group_index.max().item()=}, {G=}"

        group_frame_tangents = torch.gather(group_frame_tangents_dense, dim=1, index=group_index)

        return ProteinBBTTangent(
            bb_frame_tangents=bb_frame_tangents,
            group_frame_tangents=group_frame_tangents,
            torsion_tangents=torsion_tangents,
            batch_size=batch_size,
        )

    def __neg__(self) -> "ProteinBBTTangent":
        return optree.tree_map(lambda x: -x, self, namespace="tensordict")

    def __add__(self, other: "ProteinBBTTangent") -> "ProteinBBTTangent":
        return optree.tree_map(lambda x, y: x + y, self, other, namespace="tensordict")

    def __sub__(self, other: "ProteinBBTTangent") -> "ProteinBBTTangent":
        return optree.tree_map(lambda x, y: x - y, self, other, namespace="tensordict")

    def __pow__(self, other: Number) -> "ProteinBBTTangent":
        """Element-wise exponentiation of the tensor by a scalar.

        Useful for loss functions that require squaring the error.
        """
        return ProteinBBTTangent(
            bb_frame_tangents=self.bb_frame_tangents**other,
            group_frame_tangents=self.group_frame_tangents**other,
            torsion_tangents=self.torsion_tangents**other,
            batch_size=self.batch_size,
        )

    def __mul__(self, other: "torch.Tensor | ProteinBBTTangentCoefficient | Number") -> "ProteinBBTTangent":
        if isinstance(other, torch.Tensor):
            return self._tensor_mul(other)
        elif isinstance(other, ProteinBBTTangentCoefficient):
            return self._coefficient_mul(other)
        elif isinstance(other, Number):
            return self._scalar_mul(other)
        else:
            return NotImplemented

    def __rmul__(self, other: "torch.Tensor | ProteinBBTTangentCoefficient | Number") -> "ProteinBBTTangent":
        return self * other

    def _tensor_mul(self, other: torch.Tensor) -> "ProteinBBTTangent":
        def multiply_by_other(x):
            return batched_multiply(x, other)

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore

    def _coefficient_mul(self, other: "ProteinBBTTangentCoefficient") -> "ProteinBBTTangent":
        return ProteinBBTTangent(
            bb_frame_tangents=other.bb_frame_coefficient * self.bb_frame_tangents,
            group_frame_tangents=other.group_frame_coefficient * self.group_frame_tangents,
            torsion_tangents=batched_multiply(other.torsion_coefficient, self.torsion_tangents),
            batch_size=self.batch_size,
        )

    def _coefficient_add(self, other: "ProteinBBTTangentCoefficient") -> "ProteinBBTTangent":
        return ProteinBBTTangent(
            bb_frame_tangents=self.bb_frame_tangents._coefficient_add(other.bb_frame_coefficient),
            group_frame_tangents=self.group_frame_tangents._coefficient_add(other.group_frame_coefficient),
            torsion_tangents=batched_add(other.torsion_coefficient, self.torsion_tangents),
            batch_size=self.batch_size,
        )

    def _scalar_mul(self, other: Number) -> "ProteinBBTTangent":
        def multiply_by_other(x):
            return x * other

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore


@tensorclass_register_optree_node
@tensorclass
class ProteinBBTTangentCoefficient:
    bb_frame_coefficient: RigidTangentCoefficient
    group_frame_coefficient: RigidTangentCoefficient
    torsion_coefficient: torch.Tensor

    def get_group_frame_coefficient_dense(
        self, group_index: torch.masked.MaskedTensor, bb_mask: torch.BoolTensor, max_num_groups=None
    ) -> tuple[RigidTangentCoefficient, torch.BoolTensor]:
        return _get_group_frames_dense(
            self.group_frame_coefficient, group_index, bb_mask=bb_mask, max_num_groups=max_num_groups
        )

    @staticmethod
    def from_dense_group_frames(
        *,
        bb_frame_coefficient: RigidTangentCoefficient,
        group_frame_coefficient_dense: RigidTangentCoefficient,
        torsion_coefficient: torch.Tensor,
        group_index: torch.Tensor,
        batch_size: torch.Size,
    ) -> "ProteinBBTTangentCoefficient":
        group_frame_coefficient = torch.gather(group_frame_coefficient_dense, dim=1, index=group_index)

        return ProteinBBTTangentCoefficient(
            bb_frame_coefficient=bb_frame_coefficient,
            group_frame_coefficient=group_frame_coefficient,
            torsion_coefficient=torsion_coefficient,
            batch_size=batch_size,
        )

    def __pow__(self, other: Number) -> "ProteinBBTTangentCoefficient":
        return ProteinBBTTangentCoefficient(
            bb_frame_coefficient=self.bb_frame_coefficient**other,
            group_frame_coefficient=self.group_frame_coefficient**other,
            torsion_coefficient=self.torsion_coefficient**other,
            batch_size=self.batch_size,
        )

    def __mul__(
        self, other: "torch.Tensor | ProteinBBTTangentCoefficient | Number"
    ) -> "ProteinBBTTangentCoefficient":
        if isinstance(other, torch.Tensor):
            return self._tensor_mul(other)
        elif isinstance(other, ProteinBBTTangentCoefficient):
            return self._coefficient_mul(other)
        elif isinstance(other, Number):
            return self._scalar_mul(other)
        else:
            return NotImplemented

    def __rmul__(
        self, other: "torch.Tensor | ProteinBBTTangentCoefficient | Number"
    ) -> "ProteinBBTTangentCoefficient":
        return self * other

    def _tensor_mul(self, other: torch.Tensor) -> "ProteinBBTTangentCoefficient":
        def multiply_by_other(x):
            return batched_multiply(x, other)

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore

    def _coefficient_mul(self, other: "ProteinBBTTangentCoefficient") -> "ProteinBBTTangentCoefficient":
        return optree.tree_map(batched_multiply, self, other, namespace="tensordict")  # type: ignore

    def _scalar_mul(self, other: Number) -> "ProteinBBTTangentCoefficient":
        def multiply_by_other(x):
            return x * other

        return optree.tree_map(multiply_by_other, self, namespace="tensordict")  # type: ignore


RigidType = TypeVar("RigidType", bound=Rigid | RigidTangent | RigidTangentCoefficient)


def _get_group_frames_dense(
    group_frames: RigidType, group_index: torch.Tensor, bb_mask: torch.BoolTensor, max_num_groups=None
) -> tuple[RigidType, torch.BoolTensor]:
    group_index_unmasked = group_index * bb_mask
    dummy_index = group_index_unmasked.max() + 1 if max_num_groups is None else max_num_groups
    group_index_unmasked[~bb_mask] = dummy_index

    group_frames_dense_with_dummies = pytree_scatter(
        group_frames, index=group_index_unmasked, dim=1, dim_size=dummy_index + 1, reduce="amax"
    )
    group_frames_dense = group_frames_dense_with_dummies[:, :dummy_index]

    mask_with_dummies = scatter(
        bb_mask.int(), index=group_index_unmasked, dim=1, dim_size=dummy_index + 1, reduce="amax"
    ).bool()
    mask = mask_with_dummies[:, :dummy_index]

    return group_frames_dense, mask


def _all_selector() -> Callable:
    def inner(p: ProteinBBT, annotations=None):
        chain_id = p.meta.chain_id.get_data()
        return torch.ones_like(chain_id, dtype=bool)

    return inner


@jaxtyped(typechecker=typechecker)
def _make_group_index(
    chain_id: Int64[Tensor, " L"],
    chain_id_to_group: dict[str, int],
) -> Int64[Tensor, " L"]:
    group_index = torch.zeros_like(chain_id)

    for c, g in chain_id_to_group.items():
        group_index = torch.where(chain_id == chain_id_to_int(c), g, group_index)

    return group_index


@jaxtyped(typechecker=typechecker)
def make_group_index(
    chain_id: Int64[Tensor, "*B L"], chain_id_to_group: dict[str, int] | list[dict[str, int]]
) -> Int64[Tensor, "*B L"]:
    if chain_id.ndim == 1:
        return _make_group_index(chain_id=chain_id, chain_id_to_group=chain_id_to_group)
    elif chain_id.ndim == 2:
        B = chain_id.shape[0]
        if isinstance(chain_id_to_group, dict):
            chain_id_to_group = [chain_id_to_group] * B

        assert len(chain_id_to_group) == B

        return torch.cat(
            [_make_group_index(chain_id=c, chain_id_to_group=g)[None] for (c, g) in zip(chain_id, chain_id_to_group)],
            dim=0,
        )
    raise RuntimeError(f"Only one batch dimension is supported {chain_id.shape=}")
