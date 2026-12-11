import gzip
import pathlib
import shutil

import pytest
import torch


@pytest.fixture
def torch_cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires cuda")
    else:
        device = torch.device("cuda", torch.cuda.current_device())
        # Perform a "warmup" computation on the device, ensuring that it is
        # initialized and available.
        torch.arange(100, device=device).sum()

        return device


@pytest.fixture(scope="session")
def data_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp("structures")
    for source in (pathlib.Path(__file__).parent / "data").glob("*.gz"):
        with gzip.open(source, "rb") as compressed, (directory / source.stem).open("wb") as output:
            shutil.copyfileobj(compressed, output)
    return directory


@pytest.fixture
def structure_7k7r_mmcif_path(data_path):
    return data_path / "7k7r.cif"


@pytest.fixture
def structure_1s78_mmcif_path(data_path):
    """A structure that uses insertion codes"""
    return data_path / "1s78.cif"


@pytest.fixture
def structure_7k7r_H_mmcif_path(data_path):
    return data_path / "7k7r_H.cif"


@pytest.fixture
def structure_7k7r_pdb_path(data_path):
    return data_path / "7k7r.pdb"


@pytest.fixture
def structure_7k7r_H_pdb_path(data_path):
    return data_path / "7k7r_H.pdb"


@pytest.fixture
def structure_1s78_pdb_path(data_path):
    """A structure that uses insertion codes"""
    return data_path / "1s78.pdb"
