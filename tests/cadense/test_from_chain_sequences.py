import json

import torch

from cadense import ProteinBBT, ResidueArray

HEAVY = "EVQLVESGGGLVQPGG"  # 16 residues, includes glycines
LIGHT = "DIQMTQSPSSLSASVG"  # 16 residues


def test_from_chain_sequences_bb_mask_all_true():
    p = ProteinBBT.from_chain_sequences({"H": HEAVY, "L": LIGHT}, chain_id_to_group={"H": 0, "L": 1})

    assert p.shape == (1, len(HEAVY) + len(LIGHT))
    assert bool(p.bb_mask.all()), "every canonical residue must have a valid backbone frame"
    # grouping honoured: H -> group 0, L -> group 1
    groups = set(p.topology.group_index[p.padding_mask].tolist())
    assert groups == {0, 1}
    # geometry is finite
    assert torch.isfinite(p.bb_frames.t).all()
    assert torch.isfinite(p.torsions[p.torsions_mask]).all()


def test_glycine_residues_are_not_masked_out():
    # An all-glycine chain: the naive all-True backbone mask would drop every residue
    # (GLY has no CB), so this is the regression guard for the per-residue default mask.
    p = ProteinBBT.from_chain_sequences({"H": "GGGGGG"}, chain_id_to_group={"H": 0})
    assert bool(p.bb_mask.all())


def test_non_canonical_residue_is_masked_but_does_not_raise():
    seq = "EVQXLVES"  # unknown residue 'X' at index 3
    p = ProteinBBT.from_chain_sequences({"H": seq}, chain_id_to_group={"H": 0})

    bb = p.bb_mask[0]
    assert not bool(bb[3])  # the X residue is masked out
    canonical_idx = [0, 1, 2, 4, 5, 6, 7]
    assert bool(bb[canonical_idx].all())  # surrounding canonical residues remain valid


def test_residue_array_idealize_sets_backbone_atoms():
    ra = ResidueArray.from_chain_sequences({"H": HEAVY}, idealize_backbone=True)
    # N, CA, C present for every residue; O (slot 4) stays masked at the raw ResidueArray level
    assert ra.atom_wide_mask[..., :3].all()
    assert not ra.atom_wide_mask[..., 4].any()


def test_from_chain_sequences_full_atoms_and_residue_numbering():
    # Regression for PDBs that failed to load in PyMOL: every residue numbered 0 and
    # backbone-only (no carbonyl O / sidechains).
    p = ProteinBBT.from_chain_sequences({"H": HEAVY, "L": LIGHT}, chain_id_to_group={"H": 0, "L": 1})

    # ideal per-residue-type torsion mask restored so sidechains + psi/O get generated
    assert bool(p.torsions_mask.any())
    ra = p.to_residue_array()
    assert bool(ra.atom_wide_mask[..., 4].any()), "carbonyl O must be placed (not backbone-only)"
    mean_atoms = float(ra.atom_wide_mask.sum()) / float(ra.padding_mask.sum())
    assert mean_atoms > 5.0, f"sidechains should be generated, got {mean_atoms:.2f} atoms/residue"

    # residue numbering is 1-based per chain, not all zeros
    aid = ra.author_seq_id[ra.padding_mask]
    assert int(aid.min()) == 1
    assert int(aid.max()) == max(len(HEAVY), len(LIGHT))


def test_modeling_problem_and_transform_run_clean():
    from cadense import ModelingProblem
    from cadense.transforms import StructureModelingProblemTransform

    p = ProteinBBT.from_chain_sequences({"H": HEAVY, "L": LIGHT}, chain_id_to_group={"H": 0, "L": 1})

    mp = ModelingProblem.from_protein_bbt(p)
    assert mp.p.shape == p.shape

    out = StructureModelingProblemTransform()((p, {"id": "md_test"}))
    assert out is not None


def test_pair_embeddings_are_cropped_and_padded_on_both_residue_axes():
    from cadense import ModelingAuxData

    protein = ProteinBBT.from_chain_sequences({"H": "GAS"})
    aux = ModelingAuxData.from_protein_bbt(protein)
    values = torch.arange(18, dtype=torch.float32).reshape(1, 3, 3, 2)
    aux.plm_embedding_2d = torch.masked.masked_tensor(values, torch.ones_like(values, dtype=torch.bool))
    cropped = aux.crop(protein, torch.tensor([[True, False, True]]))
    without_pairs = ModelingAuxData.from_protein_bbt(protein)
    batch = ModelingAuxData.padded_concatenation([aux, cropped, without_pairs])

    pairs = batch.plm_embedding_2d
    torch.testing.assert_close(pairs.get_data()[0], values[0])
    torch.testing.assert_close(pairs.get_data()[1, :2, :2], values[0, [0, 2]][:, [0, 2]])
    assert pairs.get_mask()[1, :2, :2].all()
    assert not pairs.get_mask()[1, 2].any()
    assert not pairs.get_mask()[1, :, 2].any()
    assert not pairs.get_mask()[2].any()


def test_dataset_sequence_only_branch_skips_cache(tmp_path):
    import pandas as pd

    from cadense.datasets._md_dataset import MolecularDynamicsDataset
    from cadense.transforms import StructureModelingProblemTransform

    df = pd.DataFrame(
        [
            {
                "id": "md_seqonly_0",
                "split": "test",
                "binder_chains": ["H", "L"],
                "target_chains": None,
                "chain_sequences": json.dumps({"H": HEAVY, "L": LIGHT}),
            }
        ]
    )
    cache_dir = tmp_path / "cache"
    ds = MolecularDynamicsDataset(
        root=tmp_path,
        cache_dir=cache_dir,
        structure_dir=tmp_path / "structs",
        index_dataframe=df,
        transform=StructureModelingProblemTransform(),
    )

    item = ds[0]  # __getitem__ -> get_md_frame(apply_transform=True), no disk access
    assert item is not None
    assert not list(cache_dir.rglob("*.pt")), "sequence-only path must not write the .pt cache"


def test_zero_out_preserves_bb_mask_and_topology():
    from cadense.sampling._utils import zero_out_groundtruth_data

    p = ProteinBBT.from_chain_sequences({"H": HEAVY, "L": LIGHT}, chain_id_to_group={"H": 0, "L": 1})
    z = zero_out_groundtruth_data(p)

    assert torch.equal(z.bb_mask, p.bb_mask)
    assert torch.equal(z.residue_type, p.residue_type)
    assert torch.equal(z.topology.group_index, p.topology.group_index)
    assert torch.equal(z.torsions_mask, p.torsions_mask)
