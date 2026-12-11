import hashlib
from pathlib import Path

import pytest
import torch

from cadense.estimator._checkpoints import WEIGHT_SHA256, resolve_checkpoint


def test_archived_diffusion_and_loss_options():
    from cadense.dynamics import GroupedZeroCoMVPDynamics
    from cadense.estimator import ScoreMatchingLossDirect

    # These keywords are also stored in the pickled factories of training checkpoints.
    dynamics = GroupedZeroCoMVPDynamics(schedule=None, use_polymer_diffusion=False)
    loss = ScoreMatchingLossDirect(1, {"bb_x": 1.0}, [1.0], use_whitened_bb_t_loss=False)
    assert dynamics.scale == 1.0 and loss.loss_weights_block == [1.0]

    with pytest.raises(ValueError, match="polymer diffusion"):
        GroupedZeroCoMVPDynamics(schedule=None, use_polymer_diffusion=True)
    with pytest.raises(ValueError, match="whitened backbone translation"):
        ScoreMatchingLossDirect(1, {"bb_x": 1.0}, [1.0], use_whitened_bb_t_loss=True)


@pytest.fixture
def downloads(monkeypatch):
    bodies = {"https://weights.example/a/best": b"stage3", "https://weights.example/b/best": b"dist"}
    calls = []
    for model, data in zip(("stage3", "cadense-dist"), bodies.values(), strict=True):
        monkeypatch.setitem(WEIGHT_SHA256, model, hashlib.sha256(data).hexdigest())

    def download(url, dst, progress):
        calls.append(url)
        Path(dst).write_bytes(bodies[url])

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    return bodies, calls


def test_distinct_artifacts_with_same_filename_and_cache_repair(tmp_path, downloads):
    bodies, calls = downloads
    a, b = bodies
    stage3 = resolve_checkpoint("stage3", a, tmp_path)
    dist = resolve_checkpoint("cadense-dist", b, tmp_path)
    assert stage3 != dist
    assert (stage3.read_bytes(), dist.read_bytes()) == (b"stage3", b"dist")
    assert resolve_checkpoint("stage3", a, tmp_path) == stage3
    assert calls == [a, b]
    stage3.write_bytes(b"truncated")
    assert resolve_checkpoint("stage3", a, tmp_path).read_bytes() == b"stage3"
    assert calls == [a, b, a]


def test_invalid_download_or_local_file_cannot_be_used(tmp_path, downloads):
    bodies, _ = downloads
    a = next(iter(bodies))
    bodies[a] = b"wrong"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_checkpoint("stage3", a, tmp_path)
    assert not list(tmp_path.iterdir())
    local = tmp_path / "model"
    local.write_bytes(b"dist")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_checkpoint("stage3", local)
    assert resolve_checkpoint("cadense-dist", local) == local


def test_missing_artifact_and_unsafe_schemes(tmp_path, monkeypatch):
    monkeypatch.delenv("CADENSE_ZENODO_RECORD", raising=False)
    with pytest.raises(ValueError, match="Zenodo|ZENODO"):
        resolve_checkpoint("stage3")
    for url in ("http://example.com/weights", "s3://bucket/model.ckpt"):
        with pytest.raises(ValueError, match="HTTPS"):
            resolve_checkpoint("stage3", url)
    with pytest.raises(ValueError, match="Unknown model"):
        resolve_checkpoint("unknown", tmp_path)
