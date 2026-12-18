import io

import Bio.PDB
import pytest
import torch
from cadense import ProteinBBT, ResidueArray, Rigid
from cadense.extern.openfold.np import residue_constants
from cadense.io import parse_pdb
from cadense.nn.functional import pad_sequence

chi_angles_mask = torch.tensor(residue_constants.chi_angles_mask) == 1.0  # [20, 4]


def _torch_save_bytes(o):
    with io.BytesIO() as f:
        torch.save(o, f)
        f.seek(0)
        return f.getvalue()


def test_protein_bbt_from_pdb(structure_7k7r_pdb_path):
    p = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})

    assert p.shape == (1, 429)
    assert p.residue_type.shape == (1, 429)


def test_protein_bbt_from_pdb_w_ins_codes(structure_1s78_pdb_path):
    p = ProteinBBT.from_pdb(structure_1s78_pdb_path, chain_id_to_group={"A": 0, "C": 1, "D": 1})

    assert isinstance(p, ProteinBBT)
    assert p.shape == (1, 991)
    assert p.residue_type.shape == (1, 991)


def test_protein_bbt_from_mmcif_smoke(structure_7k7r_mmcif_path):
    p = ProteinBBT.from_mmcif(structure_7k7r_mmcif_path, chain_id_to_group={"A": 0, "B": 1}, use_seqres=True)

    assert isinstance(p, ProteinBBT)
    assert p.shape == (1, 443)
    assert p.residue_type.shape == (1, 443)


def test_protein_bbt_from_mmcif_w_ins_codes(structure_1s78_mmcif_path):
    p = ProteinBBT.from_mmcif(structure_1s78_mmcif_path, chain_id_to_group={"A": 0, "C": 1, "D": 1}, use_seqres=True)

    assert isinstance(p, ProteinBBT)
    # print(p.shape)
    # print(p.residue_type.shape)
    assert p.shape == (1, 1064)
    assert p.residue_type.shape == (1, 1064)


@pytest.mark.skip(reason="we temporarily disable use of H atoms")
def test_protein_bbt_from_mmcif_w_H(structure_7k7r_H_mmcif_path):
    p = ProteinBBT.from_mmcif(structure_7k7r_H_mmcif_path, chain_id_to_group={"A": 0, "B": 1}, use_seqres=True)

    assert p.shape == (1, 443)
    assert p.residue_type.shape == (1, 443)


def test_protein_bbt_batch(structure_7k7r_mmcif_path):
    A = ProteinBBT.from_mmcif(structure_7k7r_mmcif_path, chain_id_to_group={"A": 0, "B": 1})
    B = ProteinBBT.from_mmcif(structure_7k7r_mmcif_path, chain_id_to_group={"D": 0, "E": 1})
    batch = pad_sequence([A, B], target_length=500)

    assert batch.shape == (2, 500)


def test_protein_bbt_serialization(structure_7k7r_mmcif_path):
    p = ProteinBBT.from_mmcif(structure_7k7r_mmcif_path, chain_id_to_group={"A": 0, "B": 1})

    p_bytes = _torch_save_bytes(p)

    with io.BytesIO(p_bytes) as f:
        p_deser = torch.load(f, weights_only=False)

    assert torch.equal(p.bb_frames.t, p_deser.bb_frames.t)
    assert torch.equal(p.bb_frames.r, p_deser.bb_frames.r)


def test_bbt_idealized_rmsd(structure_7k7r_pdb_path):
    p = ResidueArray.from_pdb(structure_7k7r_pdb_path)
    p = p[p.chain_mask(["A", "B"])][None]
    bbt = ProteinBBT.from_residue_array(p, chain_id_to_group={"A": 0, "B": 0})
    print(f"{p.shape=}")
    print(f"{bbt.shape=}")

    bbt_xyz_atom_wide, mask = bbt.bbt_xyz_atom_wide
    ground_truth_xyz_atom_wide = p.xyz_atom_wide

    bbt_xyz_atom_wide[~mask] = torch.nan
    ground_truth_xyz_atom_wide[~mask] = torch.nan

    delta2 = (bbt_xyz_atom_wide - ground_truth_xyz_atom_wide).pow(2).sum(dim=-1)
    rmsd = delta2.nanmean().sqrt().item()
    print(f"{rmsd=}")
    assert rmsd < 0.1
    assert rmsd == pytest.approx(0.0806320309638977, rel=1.3e-6, abs=1e-7)


@pytest.mark.skip(reason="we temporarily disable use of H atoms")
def test_bbt_idealized_rmsd_w_H(structure_7k7r_H_pdb_path):
    p = ResidueArray.from_pdb(structure_7k7r_H_pdb_path)
    p = p[p.chain_mask(["A", "B"])][None]
    bbt = ProteinBBT.from_residue_array(p, chain_id_to_group={"A": 0, "B": 0})

    bbt_xyz_atom_wide, mask = bbt.bbt_xyz_atom_wide
    ground_truth_xyz_atom_wide = p.xyz_atom_wide

    bbt_xyz_atom_wide[~mask] = torch.nan
    ground_truth_xyz_atom_wide[~mask] = torch.nan

    delta2 = (bbt_xyz_atom_wide - ground_truth_xyz_atom_wide).pow(2).sum(dim=-1)
    rmsd = delta2.nanmean().sqrt().item()
    print(f"{rmsd=}")
    assert rmsd < 0.1
    assert rmsd == pytest.approx(0.08513259887695312, rel=1.3e-6, abs=1e-7)


def test_protein_bbt_idealized_rmsd_from_mmcif(structure_7k7r_mmcif_path):
    p = ResidueArray.from_mmcif(structure_7k7r_mmcif_path)
    p = p[p.chain_mask(["A", "B"])][None]
    bbt = ProteinBBT.from_residue_array(p, chain_id_to_group={"A": 0, "B": 0})

    bbt_xyz_atom_wide, mask = bbt.bbt_xyz_atom_wide
    ground_truth_xyz_atom_wide = p.xyz_atom_wide

    bbt_xyz_atom_wide[~mask] = torch.nan
    ground_truth_xyz_atom_wide[~mask] = torch.nan

    delta2 = (bbt_xyz_atom_wide - ground_truth_xyz_atom_wide).pow(2).sum(dim=-1)
    rmsd = delta2.nanmean().sqrt().item()
    print(f"{rmsd=}")
    assert rmsd < 0.1
    assert rmsd == pytest.approx(0.0806320309638977, rel=1.3e-6, abs=1e-7)


@pytest.mark.skip(reason="we temporarily disable use of H atoms")
def test_protein_bbt_idealized_rmsd_from_mmcif_w_H(structure_7k7r_H_mmcif_path):
    p = ResidueArray.from_mmcif(structure_7k7r_H_mmcif_path)
    p = p[p.chain_mask(["A", "B"])][None]
    bbt = ProteinBBT.from_residue_array(p, chain_id_to_group={"A": 0, "B": 0})

    bbt_xyz_atom_wide, mask = bbt.bbt_xyz_atom_wide
    ground_truth_xyz_atom_wide = p.xyz_atom_wide

    bbt_xyz_atom_wide[~mask] = torch.nan
    ground_truth_xyz_atom_wide[~mask] = torch.nan

    delta2 = (bbt_xyz_atom_wide - ground_truth_xyz_atom_wide).pow(2).sum(dim=-1)
    rmsd = delta2.nanmean().sqrt().item()
    print(f"{rmsd=}")
    assert rmsd < 0.1
    assert rmsd == pytest.approx(0.08513259887695312, rel=1.3e-6, abs=1e-7)


def test_bbt_roundtrip(structure_7k7r_pdb_path):
    bbt = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 0})

    # bbt idealized coords
    p = bbt.to_residue_array()

    # create new bbt from idealized coords
    bbt_roundtrip = ProteinBBT.from_residue_array(p)

    rmsd = bbt.rmsd(bbt_roundtrip, atom_wide_indices=list(range(42)))
    assert rmsd < 1e-5

    xyz, mask = bbt.bbt_xyz_atom_wide
    mask = mask.all(dim=-1)

    xyz_roundtrip, mask_roundtrip = bbt_roundtrip.bbt_xyz_atom_wide
    mask_roundtrip = mask_roundtrip.all(dim=-1)

    assert torch.equal(mask, mask_roundtrip)
    torch.testing.assert_close(xyz[mask], xyz_roundtrip[mask_roundtrip])


def test_bbt_com(structure_7k7r_pdb_path):
    A = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    B = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"D": 0, "E": 1})
    batch = pad_sequence([A, B], target_length=500)

    for b in range(batch.shape[0]):
        for g in range(2):
            m = (batch[b].topology.group_index == g) & batch[b].bb_mask
            t = batch[b].bb_frames.t[m]
            t_mean = t.mean(dim=0)
            print(f"{t_mean.norm()=}")
            assert t_mean.norm() < 3e-5


@pytest.mark.parametrize("chi_index", [1, 2, 3, 4])
def test_bbt_mask_chi(structure_7k7r_pdb_path, chi_index):
    bbt = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 0})

    # check that chi1-4 are present before we mask
    assert bbt.torsions_mask[:, :, (1, 2, 3, 4)].any(dim=1).all()

    # mask out chi_i
    bbt.torsions_mask[:, :, chi_index] = False

    p_masked = bbt.to_residue_array()

    bbt_chi_masked = ProteinBBT.from_residue_array(p_masked)

    for i in (1, 2, 3, 4):
        if i >= chi_index:
            assert not bbt_chi_masked.torsions_mask[:, :, i].any()


def test_protein_bbt_to_pdb_roundtrip(structure_7k7r_pdb_path):
    p = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    pdb_strings = p.to_pdb_string()
    p_roundtrip = ProteinBBT.from_pdb(io.StringIO(pdb_strings[0]), chain_id_to_group={"A": 0, "B": 1})
    assert (p.residue_type == p_roundtrip.residue_type).all()


def test_protein_bbt_to_pdb_string_w_ins_codes(structure_1s78_pdb_path):
    chain_id_to_group = {"A": 0, "C": 1, "D": 1}

    p = ProteinBBT.from_pdb(structure_1s78_pdb_path, chain_id_to_group=chain_id_to_group)
    features_orig = parse_pdb(structure_1s78_pdb_path, chain_id_to_group=chain_id_to_group)

    pdb_string = p.to_pdb_string()[0]
    features_from_bbt = parse_pdb(io.StringIO(pdb_string), chain_id_to_group=chain_id_to_group)

    masked_feature_names_except_coords = [
        "residue_index",
        "chain_index",
        "group_index",
        "chain_id",
        "author_seq_id",
        "author_ins_code",
    ]

    for x in masked_feature_names_except_coords:
        torch.testing.assert_close(
            features_orig[x].get_data()[features_orig[x].get_mask()],
            features_from_bbt[x].get_data()[features_from_bbt[x].get_mask()],
            atol=1e-2,
            rtol=1e-3,
        )

    torch.testing.assert_close(
        features_orig["residue_type"],
        features_from_bbt["residue_type"],
        atol=1e-2,
        rtol=1e-3,
    )


def test_protein_bbt_sequence(structure_7k7r_pdb_path):
    p0 = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    p1 = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"D": 0, "E": 1})
    batch = pad_sequence([p0, p1], target_length=500)

    assert len(batch.sequence) == 2
    assert isinstance(batch.sequence[0], str)
    assert isinstance(batch.sequence[1], str)

    assert batch.sequence_by_chain[0].keys() == {"A", "B"}
    assert batch.sequence_by_chain[1].keys() == {"D", "E"}


def test_protein_bbt_clone(structure_7k7r_pdb_path):
    p = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    p2 = p.clone(recurse=True)
    p3 = p.clone(recurse=False)

    assert p is not p2
    assert p.bb_frames is not p2.bb_frames
    assert p.topology is not p2.topology
    assert p.topology.residue_index is not p2.topology.residue_index

    assert p is not p3
    assert p.bb_frames is not p2.bb_frames
    assert p.topology is not p3.topology
    assert p.topology.residue_index is p3.topology.residue_index


def test_protein_bbt_evolve(structure_7k7r_pdb_path):
    p = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    t_clone = torch.zeros_like(p.bb_frames.t)
    r_clone = torch.zeros_like(p.bb_frames.r)
    bb_frames = Rigid(t=t_clone, r=r_clone, batch_size=p.bb_frames.batch_size)
    assert bb_frames.t is not p.bb_frames.t
    assert bb_frames.r is not p.bb_frames.r
    assert bb_frames is not p.bb_frames

    p2 = p.evolve(bb_frames=bb_frames)

    assert p is not p2
    assert p.torsions is p2.torsions

    assert p.bb_frames is not p2.bb_frames  # we have replaced this data member with a new one

    assert p.topology is p2.topology
    assert p.topology.residue_index is p2.topology.residue_index


def test_crop_protein_bbt_crop_away_chain(structure_1s78_pdb_path):
    # A: 555 residues, C: 214, D, 222
    gt_p = ProteinBBT.from_pdb(structure_1s78_pdb_path, chain_id_to_group={"A": 0, "C": 1, "D": 1})

    slice_A = slice(0, 555)
    keep_chA = torch.zeros((1, 555), dtype=torch.bool)

    mask = torch.ones((1, gt_p.L), dtype=torch.bool)
    mask[0, slice_A] = keep_chA

    cropped_pbbt = gt_p.crop(mask)

    # The deposited PDB also contains chain B, so selected chains A, C, D can
    # have source indices 0, 2, 3. Cropping makes C and D contiguous again.
    gold_chain_index = (gt_p.meta.chain_id[:, mask.squeeze(0)] == ord("D")).long()
    gold_group_index = gt_p.topology.group_index[:, mask.squeeze(0)] - 1
    torch.testing.assert_close(cropped_pbbt.topology.chain_index, gold_chain_index)
    torch.testing.assert_close(cropped_pbbt.topology.group_index, gold_group_index)

    assert cropped_pbbt.L == mask.sum().item()


def test_bbt_to_bio_structure(structure_1s78_pdb_path):
    p = ProteinBBT.from_pdb(structure_1s78_pdb_path, chain_id_to_group={"A": 0, "C": 1, "D": 1})
    structure = p.to_bio_structure()[0]
    assert isinstance(structure, Bio.PDB.Structure.Structure)

    pdb_io = Bio.PDB.PDBIO()
    pdb_io.set_structure(structure)

    out_f = io.StringIO()
    pdb_io.save(out_f)


def test_bbt_from_residue_array(structure_7k7r_pdb_path):
    p = ResidueArray.from_pdb(structure_7k7r_pdb_path)
    bbt = ProteinBBT.from_residue_array(p, chain_id_to_group={"A": 0, "B": 1})

    assert bbt.chain_id_list[0] == ["A", "B"]


def test_bbt_to_residue_array(structure_7k7r_pdb_path):
    bbt = ProteinBBT.from_pdb(structure_7k7r_pdb_path, chain_id_to_group={"A": 0, "B": 1})
    p = bbt.to_residue_array()
    bbt_roundtrip = ProteinBBT.from_residue_array(p)
    p_roundtrip = bbt_roundtrip.to_residue_array()

    for k in [
        "residue_type",
        "residue_index",
        "chain_id",
        "chain_index",
        "padding_mask",
        "atom_wide_mask",
        "author_seq_id",
        "author_ins_code",
    ]:
        assert torch.equal(getattr(p, k), getattr(p_roundtrip, k)), f"{k=}"

    for k in ["xyz_atom_wide"]:
        torch.testing.assert_close(getattr(p, k), getattr(p_roundtrip, k))

    # NOTE occupancies and b_factors are not round tripped


def test_bbt_align(structure_7k7r_pdb_path):
    p = ResidueArray.from_pdb(structure_7k7r_pdb_path)[None]
    bbt = ProteinBBT.from_residue_array(p)

    T = Rigid.rand()[None]
    p_T = p.clone().set("xyz_atom_wide", T(p.xyz_atom_wide))
    bbt_T = ProteinBBT.from_residue_array(p_T)

    rmsd = bbt_T.rmsd(bbt)
    print(f"{rmsd.item()=}")

    T_kabsch = bbt.kabsch(bbt_T)
    torch.testing.assert_close(T_kabsch.t, T.t, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(T_kabsch.r, T.r, atol=1e-4, rtol=1e-4)
    bbt_aligned = bbt_T.align_to(bbt)

    rmsd_aligned = bbt.rmsd(bbt_aligned)
    print(f"{rmsd_aligned.item()=}")

    assert rmsd_aligned.item() < 1e-4
