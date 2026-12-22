import csv
from dataclasses import replace
from pathlib import Path

import pytest

from cadense.structural_qc import Scores, number_antibodies, score_structure


@pytest.fixture
def pertuzumab():
    with Path("examples/pertuzumab.csv").open() as handle:
        example = next(csv.DictReader(handle))
    return {"H": example["heavy"], "L": example["light"]}


def test_numbering_uses_input_positions_and_checks_chain_roles(pertuzumab):
    heavy, light = pertuzumab["H"], pertuzumab["L"]
    pairs = {"named": pertuzumab, "other": {"C": light, "D": heavy}, "prefix": {"H": "GG" + heavy, "L": light}}
    numbered = number_antibodies(pairs)
    assert numbered["named"].h3 == range(98, 107)
    assert numbered["other"] == replace(numbered["named"], heavy="D", light="C")
    assert numbered["prefix"].h3 == range(100, 109)
    with pytest.raises(ValueError, match="chain labels"):
        number_antibodies({"swapped": {"H": light, "L": heavy}})
    with pytest.raises(ValueError, match="numbered antibody domain"):
        number_antibodies({"short": {"H": "EVQL", "L": light}})


def test_pertuzumab_geometry_and_incomplete_backbone(pertuzumab, structure_1s78_pdb_path, tmp_path):
    # Extract the example VH/VL from 1S78, converting its insertion codes
    # to the consecutive numbering emitted by the sequence-only writer.
    antibody = number_antibodies({"example": {"D": pertuzumab["H"], "C": pertuzumab["L"]}})["example"]
    residues = {"D": {}, "C": {}}
    lengths = {"D": 119, "C": 107}
    lines = []
    for line in structure_1s78_pdb_path.read_text().splitlines(keepends=True):
        if line.startswith("ATOM  ") and (chain := line[21]) in residues and line[16] in " A":
            positions = residues[chain]
            index = positions.setdefault(line[22:27], len(positions) + 1)
            if index <= lengths[chain]:
                lines.append(f"{line[:22]}{index:4d} {line[27:]}")
    path = tmp_path / "fv.pdb"
    path.write_text("".join(lines))
    scores = score_structure(path, antibody)
    assert scores == Scores(pytest.approx(5.28792), pytest.approx(1.74984), 224, 226, 2, 9, 0, 224)
    assert not scores.failures()
    path.write_text("".join(lines[1:]))
    with pytest.raises(ValueError, match="Incomplete backbone"):
        score_structure(path, antibody)


def test_qc_thresholds_are_inclusive():
    boundary = Scores(8.0, 2.0, 240, 200, 3, 10, 5, 200)
    assert not boundary.failures()
    assert Scores(8.01, 2.01, 241, 200, 4, 10, 6, 200).failures() == [
        "chain_sep",
        "normalized_hl_separation",
        "n_clashes",
        "h3_rama_outliers",
        "omega_outlier_fraction",
    ]
    assert replace(boundary, chain_sep=float("nan")).failures() == ["chain_sep"]
    assert replace(boundary, h3_length=9).failures() == ["h3_rama_outliers"]
