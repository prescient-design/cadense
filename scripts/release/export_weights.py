"""Export only the Cadense tensors for a Zenodo deposit from a trusted training artifact."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from cadense.model._frozen_esm import FrozenESM2

PLM_PREFIX = "input_conditioner.plm_model."


def export(source: Path, destination: Path, trusted_lightning: bool) -> str:
    if not source.is_file():
        raise ValueError(f"Expected a local file at {source}")
    if destination.exists():
        raise FileExistsError(destination)
    # Lightning hyperparameters contain Python objects. Only maintainers exporting a
    # checkpoint they trust should select this mode. The inference CLI never uses it.
    checkpoint = torch.load(source, map_location="cpu", weights_only=not trusted_lightning, mmap=True)
    state = checkpoint["state_dict"] if trusted_lightning else checkpoint
    frozen = FrozenESM2().half().state_dict()
    seen = set()
    weights = {}
    for key, tensor in state.items():
        name = ".".join(part for part in key.split(".") if part != "_orig_mod")
        if name in seen or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Duplicate or non-tensor state entry {name}")
        seen.add(name)
        if name.startswith(PLM_PREFIX):
            upstream_name = name.removeprefix(PLM_PREFIX)
            expected = frozen.pop(upstream_name)
            if tensor.dtype != expected.dtype or not torch.equal(tensor, expected):
                raise ValueError(f"Frozen ESM-2 differs from its pinned upstream revision at {name}")
        else:
            weights[name] = tensor.detach().contiguous().clone()
    if frozen or not weights:
        raise ValueError("Incomplete checkpoint or ESM-2 tensor coverage")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        artifact = Path(tmp) / "weights.safetensors"
        save_file(weights, artifact)
        with artifact.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        os.link(artifact, destination)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--trusted-lightning",
        action="store_true",
        help="Read a trusted local Lightning pickle, including its Python objects.",
    )
    args = parser.parse_args()
    print(export(args.source, args.destination, args.trusted_lightning), args.destination.name)
