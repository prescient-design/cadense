import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from cadense import estimator, sampling
from cadense.callbacks import SaveSamples
from cadense.cmdline import _acceptance, generate, inference, prepare_sequences
from cadense.cmdline.prepare_sequences import sequence_index
from cadense.structural_qc import InvalidStructure, Scores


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
def test_num_samples_skips_qc_and_pools_the_requested_ensemble(tmp_path, monkeypatch, filetype):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    path = tmp_path / f"inputs.{filetype}"
    path.write_text(
        "name,heavy,light\nfab,EVQL,DIQM\nvhh,QVQL,\n"
        if filetype == "csv"
        else ">fab:H\nEVQL\n>vhh\nQVQL\n>fab:L\nDIQM\n"
    )
    root = tmp_path / "my results"
    calls = []

    def generate(cfg, *, structure_progress):
        assert structure_progress.total == 40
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
        sys,
        "argv",
        ["cadense_generate", f"--{filetype}", str(path), "--output", str(root), "--num-samples", "20", "--seed", "42"],
    )
    inference.main()
    assert calls == [("cadense", 15, 42, 200), ("cadense-dist", 5, 43, 200)]
    assert not (root / "attempts.csv").exists()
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

    def generate(cfg, *, structure_progress):
        assert structure_progress.total == 1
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


@pytest.fixture
def identity_sampler(monkeypatch):
    """Exercise the real batching and PDB writer without loading any weights."""
    model = torch.nn.Identity()
    model.dynamics = SimpleNamespace(set_modeling_task=lambda *args: None)
    sampler = SimpleNamespace(dynamics=model.dynamics, sample=lambda protein, *args, **kwargs: (protein, {}))
    monkeypatch.setattr(estimator, "load_release_estimator", lambda **kwargs: model)
    monkeypatch.setattr(sampling, "PredictorCorrectorSampler", lambda **kwargs: sampler)
    monkeypatch.setattr(generate, "_configure_logger", lambda **kwargs: None)
    return sampler


def test_one_progress_bar_across_inputs_models_and_partial_batches(tmp_path, monkeypatch, identity_sampler):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    path = tmp_path / "inputs.fa"
    path.write_text(">first\nEVQL\n>second\nQVQL\n")
    root = tmp_path / "out"
    bars = MagicMock()
    progress = bars.return_value.__enter__.return_value
    monkeypatch.setattr(inference, "tqdm", bars)
    monkeypatch.setattr(generate, "tqdm", bars)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cadense_generate", "--fasta", str(path), "--output", str(root), "--num-samples", "7", "--batch-size", "3"],
    )
    inference.main()
    bars.assert_called_once()
    assert bars.call_args.kwargs["total"] == 14
    assert progress.set_description.call_args_list == [call("Generating (cadense)"), call("Generating (cadense-dist)")]
    # Two inputs each get 3 + 2 from Cadense, then 2 from Cadense-dist.
    assert progress.update.call_args_list == [call(n) for n in (3, 3, 2, 2, 2, 2)]
    bars.return_value.__exit__.assert_called_once()
    assert len(pd.read_csv(root / "samples.csv")) == 14


def test_failed_save_does_not_advance_progress(tmp_path, monkeypatch, identity_sampler):
    path = tmp_path / "inputs.fa"
    path.write_text(">first\nEVQL\n")
    root = tmp_path / "out"
    bars = MagicMock()
    monkeypatch.setattr(inference, "tqdm", bars)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cadense_generate", "--fasta", str(path), "--output", str(root), "--model", "cadense", "--num-samples", "10"],
    )
    save = SaveSamples.on_after_sample_batch

    def fail_second_batch(self, **kwargs):
        if self.rows:
            raise OSError("Cannot save second batch")
        save(self, **kwargs)

    monkeypatch.setattr(SaveSamples, "on_after_sample_batch", fail_second_batch)
    with pytest.raises(OSError, match="second batch"):
        inference.main()
    bars.return_value.__enter__.return_value.update.assert_called_once_with(5)
    bars.return_value.__exit__.assert_called_once()
    assert not (root / "samples.csv").exists()


def test_hydra_progress_covers_all_epochs(tmp_path, monkeypatch, identity_sampler):
    path = tmp_path / "inputs.parquet"
    sequence_index(sequences=["first:H=EVQL", "second:H=QVQL"]).to_parquet(path, index=False)
    with initialize_config_module(config_module="cadense.hydra_config", version_base=None):
        cfg = compose(config_name="sequence_only")
    cfg.datamodule.index_path = str(path)
    cfg.output_path = str(tmp_path / "out")
    cfg.num_generate_epochs = 3
    bars = MagicMock()
    monkeypatch.setattr(generate, "tqdm", bars)
    generate.generate(cfg)
    assert bars.call_args.kwargs["total"] == 6
    assert bars.return_value.__enter__.return_value.update.call_args_list == [call(1)] * 6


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


@pytest.mark.parametrize(
    "args",
    [
        ["--num-accepted", "0"],
        ["--num-accepted", "4", "--num-samples", "4"],
        ["--num-samples", "20", "--num-accepted", "20"],
        ["--num-samples", "20", "--max-attempts", "100"],
        ["--num-accepted", "4", "--max-attempts", "3"],
        ["--max-attempts", "19"],
    ],
)
def test_invalid_qc_budget_fails_before_generation(tmp_path, monkeypatch, args):
    root = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["cadense_generate", "--csv", "examples/pertuzumab.csv", "--output", str(root), *args]
    )
    with pytest.raises(SystemExit) as error:
        inference.main()
    assert error.value.code == 2 and not root.exists()


@pytest.mark.parametrize("flags", [[], ["--num-accepted", "4"]])
def test_qc_rejects_mixed_paired_and_heavy_only_inputs(tmp_path, monkeypatch, capsys, flags):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    path = tmp_path / "inputs.fa"
    path.write_text(Path("examples/pertuzumab.fasta").read_text() + "\n>single\nEVQL\n")
    root = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["cadense_generate", "--fasta", str(path), "--output", str(root), *flags])
    with pytest.raises(SystemExit) as error:
        inference.main()
    assert error.value.code == 2 and not root.exists()
    message = capsys.readouterr().err
    assert "md_single" in message and "--num-samples" in message


@pytest.mark.parametrize("filetype,flags", [("csv", []), ("fasta", ["--max-attempts", "21"])])
def test_default_replaces_rejections_to_reach_20_accepted(tmp_path, monkeypatch, identity_sampler, filetype, flags):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    root = tmp_path / "out"
    path = f"examples/pertuzumab.{filetype}"
    monkeypatch.setattr(sys, "argv", ["cadense_generate", f"--{filetype}", path, "--output", str(root), *flags])
    draws = Counter()

    def score(pdb, antibody):
        model = pdb.parts[-3]
        draws[model] += 1
        reject = model == "cadense" and draws[model] == 1
        return Scores(9 if reject else 5, 1.7, 230, 226, 1, 9, 0, 224)

    monkeypatch.setattr(_acceptance, "score_structure", score)
    inference.main()
    assert draws == {"cadense": 16, "cadense-dist": 5}
    samples = pd.read_csv(root / "samples.csv")
    attempts = pd.read_csv(root / "attempts.csv")
    assert samples.model.value_counts().to_dict() == {"cadense": 15, "cadense-dist": 5}
    assert attempts.loc[attempts.accepted, "pdb"].tolist() == samples.pdb.tolist()
    assert attempts.loc[~attempts.accepted, "reasons"].tolist() == ["chain_sep"]


@pytest.mark.parametrize("flags,verbose", [([], False), (["--verbose"], True), (["--verbose", "--no-verbose"], False)])
def test_accepted_quota_per_model_and_input(tmp_path, monkeypatch, identity_sampler, capsys, flags, verbose):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    path = tmp_path / "two.fa"
    example = Path("examples/pertuzumab.fasta").read_text()
    path.write_text("\n".join(example.replace("pertuzumab", name) for name in ("first", "second")))
    root = tmp_path / "out"
    bars = MagicMock()
    progress = bars.return_value.__enter__.return_value
    monkeypatch.setattr(inference, "tqdm", bars)
    draws = Counter()

    def score(pdb, antibody):
        assert pdb.is_file() and antibody.h3 == range(98, 107)
        key = (pdb.stem.rsplit("_", 1)[0], pdb.parts[-3])
        draws[key] += 1
        reject = key in {("md_first", "cadense"), ("md_second", "cadense-dist")} and draws[key] == 1
        return Scores(9 if reject else 5, 1.7, 230, 226, 1, 9, 0, 224)

    monkeypatch.setattr(_acceptance, "score_structure", score)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cadense_generate",
            "--fasta",
            str(path),
            "--output",
            str(root),
            "--num-accepted",
            "7",
            "--batch-size",
            "3",
            "--max-attempts",
            "8",
            "--seed",
            "42",
            *flags,
        ],
    )
    inference.main()
    bars.assert_called_once()
    assert bars.call_args.kwargs["total"] == 14
    assert progress.update.call_args_list == [call(n) for n in (2, 3, 3, 2, 2, 1, 1)]
    output = capsys.readouterr().out
    assert "Wrote 14 structures" in output
    if verbose:
        assert progress.set_postfix.call_args.kwargs == dict(attempted=16, rejected=2, refresh=False)
        assert "QC accepted 14 of 16 attempts. Rejected 2." in output
        assert "Targeting 5 passing structures" in output
    else:
        progress.set_postfix.assert_not_called()
        assert "attempt" not in output.lower() and "reject" not in output.lower()
        assert "Targeting" not in output and "instantiating" not in output
    samples = pd.read_csv(root / "samples.csv")
    attempts = pd.read_csv(root / "attempts.csv")
    assert samples.groupby(["id", "model"]).size().to_dict() == {
        (name, model): n for name in ("md_first", "md_second") for model, n in (("cadense", 5), ("cadense-dist", 2))
    }
    assert attempts.groupby("id").attempt.apply(list).tolist() == [list(range(1, 9))] * 2
    assert attempts.pdb.is_unique and all((root / p).is_file() for p in attempts.pdb)
    assert attempts.loc[attempts.accepted, "pdb"].tolist() == samples.pdb.tolist()
    assert attempts.loc[~attempts.accepted, "reasons"].tolist() == ["chain_sep"] * 2
    assert all("/rejected/" in p for p in attempts.loc[~attempts.accepted, "pdb"])
    assert len(list(root.glob("*/structures/*.pdb"))) == 14
    for model in ("cadense", "cadense-dist"):
        metrics = pd.read_parquet(root / model / "metrics/output_rank0.parquet")
        assert metrics.accepted.tolist() == attempts[attempts.model == model].accepted.tolist()
        assert all(Path(p).is_file() for p in metrics.s3_path_generated)


@pytest.mark.parametrize(
    "model,expected_models,flags",
    [("mixed", ["cadense"] * 4 + ["cadense-dist"], []), ("cadense", ["cadense"] * 5, ["-v"])],
)
def test_attempt_limit_keeps_partial_results(tmp_path, monkeypatch, identity_sampler, model, expected_models, flags):
    monkeypatch.delenv("CADENSE_WEIGHTS", raising=False)
    root = tmp_path / "out"

    def score(pdb, antibody):
        if pdb.parts[-3] == "cadense":
            raise InvalidStructure("Incomplete backbone")
        return Scores(5, 1.7, 230, 226, 1, 9, 0, 224)

    monkeypatch.setattr(_acceptance, "score_structure", score)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cadense_generate",
            "--csv",
            "examples/pertuzumab.csv",
            "--output",
            str(root),
            "--model",
            model,
            "--num-accepted",
            "4",
            "--max-attempts",
            "5",
            *flags,
        ],
    )
    with pytest.raises(SystemExit, match="Attempt limit reached.*md_pertuzumab.*accepted") as error:
        inference.main()
    assert ("5 total attempts" in str(error.value)) == bool(flags)
    assert "samples.partial.csv" in str(error.value) and "attempts.csv" in str(error.value)
    assert not (root / "samples.csv").exists()
    attempts = pd.read_csv(root / "attempts.csv")
    assert attempts.model.tolist() == expected_models
    assert attempts.loc[~attempts.accepted, "reasons"].str.contains("Incomplete backbone").all()
    partial = pd.read_csv(root / "samples.partial.csv")
    assert partial.model.tolist() == [m for m in expected_models if m == "cadense-dist"]
    assert all((root / p).is_file() for p in attempts.pdb)
