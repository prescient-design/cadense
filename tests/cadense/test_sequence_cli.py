import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from cadense.cmdline import inference, prepare_sequences
from cadense.cmdline.prepare_sequences import sequence_index


def test_example_files_match():
    csv = sequence_index(csv=Path("examples/pertuzumab.csv"))
    fasta = sequence_index(fasta=Path("examples/pertuzumab.fasta"))
    pd.testing.assert_frame_equal(csv, fasta)
    assert csv.id.tolist() == ["md_pertuzumab"]
    assert [len(seq) for seq in json.loads(csv.chain_sequences[0]).values()] == [119, 107]


def test_fasta_pairs_by_id_and_accepts_wrapping_and_single_chains(tmp_path):
    path = tmp_path / "inputs.fa"
    path.write_text(">fab:L notes\ndiq\nmtq\n>vhh\nEVQ\n>fab:H\nEVQL\n>inline\nQVQL:DIVL\n")
    df = sequence_index(fasta=path)
    assert df.id.tolist() == ["md_fab", "md_vhh", "md_inline"]
    assert df.binder_chains.tolist() == [["H", "L"], ["H"], ["H", "L"]]
    assert df.chain_sequences.map(json.loads).tolist() == [
        {"H": "EVQL", "L": "DIQMTQ"},
        {"H": "EVQ"},
        {"H": "QVQL", "L": "DIVL"},
    ]


def test_csv_ids_and_empty_lights_are_preserved(tmp_path):
    path = tmp_path / "inputs.csv"
    path.write_text("name,heavy,light\n001,EVQL,\nNA,QVQL,NA\n")
    df = sequence_index(csv=path)
    assert df.id.tolist() == ["md_001", "md_NA"]
    assert df.chain_sequences.map(json.loads).tolist() == [{"H": "EVQL"}, {"H": "QVQL", "L": "NA"}]


@pytest.mark.parametrize(
    "text,match",
    [
        ("", "header"),
        ("EVQ\n>name\nACD", "header"),
        (">\nEVQ", "identifier"),
        (">fab:L\nDIQ", "Missing heavy"),
        (">fab:H\nEVQ\n>fab:H\nQQQ", "Duplicate"),
        (">fab\nEVQ\n>fab:L\nQQQ", "Duplicate"),
        (">fab\nEVQ\n>fab\nQQQ", "Duplicate"),
        (">name:X\nEVQ", "paired FASTA"),
        (">fab\nEVQ:", "canonical"),
        (">name:H\nEG*V", "canonical"),
        (">name\n>other\nEVQ", "canonical"),
        (">fab/a\nEVQ\n>fab_a\nEVQ", "Duplicate input"),
    ],
)
def test_invalid_fasta_is_rejected(tmp_path, text, match):
    path = tmp_path / "bad.fa"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        sequence_index(fasta=path)


@pytest.mark.parametrize("name", ["cadense", "stage3", "cadense-dist"])
def test_model_config_uses_canonical_name(name):
    with initialize_config_module(config_module="cadense.hydra_config", version_base=None):
        cfg = compose(config_name="sequence_only", overrides=[f"estimator={name}"])
    assert cfg.estimator.model == ("cadense-dist" if name == "cadense-dist" else "cadense")


@pytest.mark.parametrize(
    "total,counts",
    [
        (1, {"cadense": 1}),
        (2, {"cadense": 1, "cadense-dist": 1}),
        (7, {"cadense": 5, "cadense-dist": 2}),
        (100, {"cadense": 75, "cadense-dist": 25}),
        (500, {"cadense": 375, "cadense-dist": 125}),
    ],
)
def test_exact_sample_budget(total, counts):
    assert inference._allocation("mixed", total) == counts


@pytest.mark.parametrize("filetype", ["csv", "fasta"])
def test_file_cli_builds_and_pools_the_requested_ensemble(tmp_path, monkeypatch, filetype):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    path = tmp_path / f"inputs.{filetype}"
    path.write_text(
        "name,heavy,light\nfab,EVQL,DIQM\nvhh,QVQL,\n"
        if filetype == "csv"
        else ">fab:H\nEVQL\n>vhh\nQVQL\n>fab:L\nDIQM\n"
    )
    root = tmp_path / "my results"
    calls = []

    def generate(cfg):
        calls.append((cfg.estimator.model, cfg.num_samples, cfg.seed, cfg.sampler.num_predictor_steps))
        data = instantiate(cfg.datamodule)
        data.setup("test")
        folder = Path(cfg.callbacks.save_samples.root)
        folder.mkdir(parents=True)
        rows = []
        for batch in data.test_dataloader():
            assert batch.annotations[0]["sequence_only"]
            name = batch.annotations[0]["id"]
            for i in range(cfg.num_samples):
                pdb = folder / f"{name}_{i}.pdb"
                pdb.touch()
                rows.append({"id": name, "s3_path_generated": str(pdb)})
        return pd.DataFrame(rows)

    monkeypatch.setattr(inference, "generate", generate)
    monkeypatch.setattr(
        sys, "argv", ["cadense_generate", f"--{filetype}", str(path), "--output", str(root), "--seed", "42"]
    )
    inference.main()
    assert calls == [("cadense", 15, 42, 200), ("cadense-dist", 5, 43, 200)]
    rows = pd.read_csv(root / "samples.csv")
    assert rows.groupby(["id", "model"]).size().to_dict() == {
        (name, model): count for name in ["md_fab", "md_vhh"] for model, count in [("cadense", 15), ("cadense-dist", 5)]
    }
    assert all((root / pdb).is_file() and not Path(pdb).is_absolute() for pdb in rows.pdb)
    with pytest.raises(SystemExit) as e:
        inference.main()
    assert e.value.code == 2 and len(calls) == 2


def test_single_model_and_local_weights(tmp_path, monkeypatch):
    root = tmp_path / "out"
    weights = tmp_path / "cadense_dist.safetensors"
    weights.touch()
    path = tmp_path / "in.fa"
    path.write_text(">vhh\nEVQL")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cadense_generate",
            "--fasta",
            str(path),
            "--model",
            "cadense-dist",
            "--output",
            str(root),
            "--weights-dir",
            str(tmp_path),
            "--num-samples",
            "1",
            "--steps",
            "1",
        ],
    )

    def generate(cfg):
        assert cfg.estimator.model == "cadense-dist"
        assert cfg.estimator.checkpoint_path == str(weights)
        assert cfg.num_samples == cfg.num_samples_per_batch == cfg.sampler.num_predictor_steps == 1
        pdb = Path(cfg.output_path) / "structures" / "vhh.pdb"
        pdb.parent.mkdir(parents=True)
        pdb.touch()
        return pd.DataFrame([{"id": "md_vhh", "s3_path_generated": str(pdb)}])

    monkeypatch.setattr(inference, "generate", generate)
    inference.main()
    assert pd.read_csv(root / "samples.csv").model.tolist() == ["cadense-dist"]


def test_preparation_command_accepts_fasta(tmp_path, monkeypatch):
    out = tmp_path / "inputs.parquet"
    monkeypatch.setattr(
        sys, "argv", ["cadense_prepare_sequences", "--fasta", "examples/pertuzumab.fasta", "--out-parquet", str(out)]
    )
    prepare_sequences.main()
    assert pd.read_parquet(out).id.tolist() == ["md_pertuzumab"]


def test_hydra_dispatch_preserves_overrides(monkeypatch):
    argv = ["cadense_generate", "--config-name=sequence_only", "estimator=cadense", "datamodule.index_path=in.parquet"]
    seen = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(inference, "hydra_main", lambda: seen.extend(sys.argv))
    inference.main()
    assert seen == argv


@pytest.mark.parametrize(
    "extra", [["--num-samples", "0"], ["--batch-size", "-1"], ["--fasta", "other.fa"], ["--steps", "0"]]
)
def test_invalid_invocation_fails_before_generation(tmp_path, monkeypatch, extra):
    root = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["cadense_generate", "--csv", "examples/pertuzumab.csv", "--output", str(root), *extra]
    )
    with pytest.raises(SystemExit) as e:
        inference.main()
    assert e.value.code == 2 and not root.exists()
