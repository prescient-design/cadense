"""Checksum-pinned tensor weights for the two published model architectures."""

import hashlib
import os
import tempfile
from importlib.resources import files
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit

import hydra
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from cadense.model._frozen_esm import ESM_REPOSITORY, ESM_REVISION

# SHA-256 of the safetensors exported from the two paper checkpoints.
WEIGHT_SHA256 = {
    "cadense": "5cff0504194405ecb1efd06584b15db15b11b252a78969789aa8409eca742dfc",
    "cadense-dist": "5e6642a149bc6578e6eebc9dd5951d0f4663369c110cfaf9ae6899a97a214c74",
}
# Pin the Zenodo version that contains these two checkpoints.
_DEFAULT_ZENODO_RECORD = "25108010"
WEIGHT_FILENAMES = {
    "cadense": "cadense.safetensors",
    "cadense-dist": "cadense_dist.safetensors",
}
# Earlier record versions and user scripts used the training-stage name.
_LEGACY_CADENSE = "stage3"


def _canonical_model(model: str) -> str:
    return "cadense" if model == _LEGACY_CADENSE else model


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve_checkpoint(model: str, checkpoint_path=None, cache_dir=None) -> Path:
    """Verify a local file or cache a verified HTTPS download by content digest."""
    model = _canonical_model(model)
    if model not in WEIGHT_SHA256:
        raise ValueError(f"Unknown model {model!r}. Choose one of {', '.join(WEIGHT_SHA256)}.")
    digest = WEIGHT_SHA256[model]
    legacy_url = None
    if checkpoint_path is None:
        record = os.getenv("CADENSE_ZENODO_RECORD", _DEFAULT_ZENODO_RECORD)
        if not record.isascii() or not record.isdigit():
            raise ValueError("CADENSE_ZENODO_RECORD must be a numeric Zenodo version record ID.")
        record_files = f"https://zenodo.org/records/{record}/files"
        checkpoint_path = f"{record_files}/{WEIGHT_FILENAMES[model]}"
        legacy_name = _LEGACY_CADENSE if model == "cadense" else model
        legacy_url = f"{record_files}/{legacy_name}.safetensors"
    source = str(checkpoint_path)
    scheme = urlsplit(source).scheme
    if not scheme:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {model} weights at {path}")
        return path
    if scheme != "https" or not urlsplit(source).netloc:
        raise ValueError("Release weights require a local file or an HTTPS URL")
    cache = Path(cache_dir or os.getenv("CADENSE_CACHE_DIR") or Path(torch.hub.get_dir()) / "cadense_checkpoints")
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / f"{digest}.safetensors"
    if destination.is_file() and sha256_file(destination) == digest:
        return destination
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "download"
        try:
            torch.hub.download_url_to_file(source, str(staged), progress=False)
        except HTTPError as exc:
            if legacy_url is None or exc.code != 404:
                raise
            exc.close()
            torch.hub.download_url_to_file(legacy_url, str(staged), progress=False)
        if sha256_file(staged) != digest:
            raise ValueError(f"SHA-256 mismatch for {model} download")
        staged.replace(destination)
    return destination


def load_release_estimator(model: str, checkpoint_path=None, cache_dir=None, map_location="cpu"):
    model = _canonical_model(model)
    path = resolve_checkpoint(model, checkpoint_path, cache_dir)
    cfg_text = files("cadense.estimator").joinpath("architectures", f"{model}.yaml").read_text()
    estimator = hydra.utils.instantiate(OmegaConf.create(cfg_text))
    state = load_file(str(path), device="cpu")
    prefix = "input_conditioner.plm_model."
    if any(key.startswith(prefix) for key in state):
        raise ValueError("Unexpected frozen ESM-2 parameters in the Cadense artifact")
    state.update({prefix + k: v for k, v in estimator.input_conditioner.plm_model.state_dict().items()})
    estimator.load_state_dict(state, strict=True)
    estimator.release_weights = {
        "model": model,
        "sha256": WEIGHT_SHA256[model],
        "architecture_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
        "esm_repository": ESM_REPOSITORY,
        "esm_revision": ESM_REVISION,
    }
    return estimator.to(map_location).eval()


def load_trusted_training_checkpoint(checkpoint_path, map_location=None, **kwargs):
    """Historical local or S3 Lightning checkpoints from a trusted training run."""
    from .estimator import Estimator

    if urlsplit(str(checkpoint_path)).scheme not in ("", "s3"):
        raise ValueError("Use a safetensors release model to load weights over HTTPS")
    return Estimator.load_from_checkpoint(checkpoint_path, map_location=map_location, **kwargs)
