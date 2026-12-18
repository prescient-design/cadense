import hashlib
from pathlib import Path
from urllib.error import HTTPError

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
        if url not in bodies:
            raise HTTPError(url, 404, "Not Found", None, None)
        Path(dst).write_bytes(bodies[url])

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    return bodies, calls


@pytest.mark.parametrize("legacy_only", [False, True], ids=["published-names", "earlier-names"])
@pytest.mark.parametrize("record_override", [None, "12345"], ids=["default-record", "record-override"])
@pytest.mark.parametrize(
    "model,filename,payload",
    [("stage3", "cadense.safetensors", b"stage3"), ("cadense-dist", "cadense_dist.safetensors", b"dist")],
)
def test_zenodo_record_filenames(
    tmp_path, monkeypatch, downloads, model, filename, payload, legacy_only, record_override
):
    bodies, calls = downloads
    monkeypatch.delenv("CADENSE_ZENODO_RECORD", raising=False)
    if record_override is not None:
        monkeypatch.setenv("CADENSE_ZENODO_RECORD", record_override)
    record_files = f"https://zenodo.org/records/{record_override or '25108010'}/files"
    published = f"{record_files}/{filename}"
    earlier = f"{record_files}/{model}.safetensors"
    bodies[earlier] = payload
    if not legacy_only:
        bodies[published] = payload

    path = resolve_checkpoint(model, cache_dir=tmp_path)
    assert path.read_bytes() == payload
    assert resolve_checkpoint(model, cache_dir=tmp_path) == path
    assert calls == ([published, earlier] if legacy_only else [published])


@pytest.mark.parametrize("source,status", [(None, 403), ("https://weights.example/explicit", 404)])
def test_zenodo_fallback_only_for_missing_record_file(tmp_path, monkeypatch, source, status):
    monkeypatch.setenv("CADENSE_ZENODO_RECORD", "12345")
    calls = []

    def unavailable(url, dst, progress):
        calls.append(url)
        raise HTTPError(url, status, "Unavailable", None, None)

    monkeypatch.setattr(torch.hub, "download_url_to_file", unavailable)
    with pytest.raises(HTTPError) as exc:
        resolve_checkpoint("stage3", source, tmp_path)
    assert exc.value.code == status
    assert calls == [source or "https://zenodo.org/records/12345/files/cadense.safetensors"]
    assert not list(tmp_path.iterdir())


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
    monkeypatch.setenv("CADENSE_ZENODO_RECORD", "invalid")
    with pytest.raises(ValueError, match="numeric Zenodo version record ID"):
        resolve_checkpoint("stage3")
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint("stage3", tmp_path / "missing.safetensors")
    for url in ("http://example.com/weights", "s3://bucket/model.ckpt"):
        with pytest.raises(ValueError, match="HTTPS"):
            resolve_checkpoint("stage3", url)
    with pytest.raises(ValueError, match="Unknown model"):
        resolve_checkpoint("unknown", tmp_path)
