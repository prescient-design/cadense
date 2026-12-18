import json
from types import SimpleNamespace

import pandas as pd
import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from cadense import ProteinBBT
from cadense.cmdline.prepare_sequences import parse_sequences_arg, row_from_chain_sequences
from cadense.guidance import TemplateResPairHarmonicPotentialGuidance
from cadense.hydra import instantiate_dict_cfg
from cadense.sampling import PredictorCorrectorSampler


def test_public_profile_builds_local_sequence_batches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parquet = tmp_path / "inputs.parquet"
    row = row_from_chain_sequences(*parse_sequences_arg("fab:H=EVQLVESGGG,L=DIQMTQSPSS"))
    pd.DataFrame([row]).to_parquet(parquet)
    with initialize_config_module(config_module="cadense.hydra_config", version_base=None):
        cfg = compose(config_name="sequence_only", overrides=[f"datamodule.index_path={parquet}"])
    assert not cfg.logger and cfg.zero_out_input_batch
    assert cfg.estimator.model == "cadense" and cfg.estimator.checkpoint_path is None
    assert cfg.sampler._target_ == "cadense.sampling.PredictorCorrectorSampler"
    callbacks = instantiate_dict_cfg(cfg.callbacks)
    assert [type(callback).__name__ for callback in callbacks] == ["SaveSamples"]
    data = instantiate(cfg.datamodule)
    data.setup("test")
    batch = next(iter(data.test_dataloader()))
    assert batch.annotations[0]["sequence_only"]
    assert batch.mp.p.sequence_by_chain[0] == json.loads(row["chain_sequences"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"guidance_modules": [TemplateResPairHarmonicPotentialGuidance()]},
        {"t_max": 0.5},
    ],
)
@pytest.mark.parametrize("zero", [False, True])
def test_reference_modes_reject_placeholder_geometry(kwargs, zero):
    sampler = PredictorCorrectorSampler(dynamics=None, score_estimator=SimpleNamespace(), **kwargs)
    p = ProteinBBT.from_chain_sequences({"H": "EVQLVESGGG"})
    with pytest.raises(ValueError, match="reference coordinates"):
        sampler.sample(p, None, None, zero_out_input_batch=zero)


@pytest.mark.parametrize("spec", ["fab:H=EVQ...", "fab:H=EVQ,H=DIQ", "fab:HEAVY=EVQ", "fab:H="])
def test_invalid_sequences_are_rejected(spec):
    with pytest.raises(ValueError):
        row_from_chain_sequences(*parse_sequences_arg(spec))


def test_structure_file_takes_precedence_over_sequence_annotation(tmp_path, structure_1s78_pdb_path):
    from cadense.datasets import MolecularDynamicsDataset

    row = row_from_chain_sequences("pdb", {"C": "EVQLVESGGG"})
    row["structure_file_path"] = str(structure_1s78_pdb_path)
    dataset = MolecularDynamicsDataset(
        root=tmp_path, cache_dir=tmp_path / "cache", structure_dir=tmp_path, index_dataframe=pd.DataFrame([row])
    )
    protein, annotations = dataset.get_md_frame(0)
    assert not annotations.get("sequence_only")
    assert protein.L > len("EVQLVESGGG")
    dataset.require_sequences = True
    with pytest.raises(ValueError, match="Expected a sequence-only row"):
        dataset.get_md_frame(0)
