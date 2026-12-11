import numpy as np
import pytest
import torch
from scipy.optimize.elementwise import find_root

from cadense.distributions._so3 import igSO3_cdf, igSO3_inverse_cdf
from cadense.math import find_root_chandrupatla

devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_root_matches_scipy_for_broadcast_brackets(device, dtype):
    targets = torch.tensor([0.0, 0.125, 1.0, 2.75, 8.0], dtype=dtype, device=device)
    start = torch.tensor([[0.0], [2.0]], dtype=dtype, device=device)
    stop = 2 - start
    root, meta = find_root_chandrupatla(lambda x: x**3 - targets, start, stop)

    eps = torch.finfo(dtype).eps
    expected = find_root(
        lambda x, c: x**3 - c,
        (start.cpu().numpy(), stop.cpu().numpy()),
        args=(targets.cpu().numpy(),),
        tolerances={"xatol": 2 * eps, "xrtol": eps, "fatol": 0, "frtol": 0},
    )
    assert expected.success.all() and meta["converged"].all()
    assert root.device == start.device and root.dtype == dtype
    np.testing.assert_allclose(root.cpu().numpy(), expected.x, rtol=2 * eps, atol=2 * eps)
    assert (meta["iterations"][:, [0, -1]] == 0).all()
    assert (meta["iterations"][:, 2] == 1).all()


def test_iteration_limit_returns_best_endpoint_per_root():
    targets = torch.tensor([0.0, 0.125, 1.0])
    args = (lambda x: x**3 - targets, torch.tensor(0.0), torch.tensor(2.0))
    initial, meta = find_root_chandrupatla(*args, max_iter=0)
    torch.testing.assert_close(initial, torch.zeros_like(targets))
    assert meta["converged"].tolist() == [True, False, False]
    assert meta["iterations"].tolist() == [0, 0, 0]
    root, meta = find_root_chandrupatla(*args, max_iter=1)
    assert root.tolist() == [0.0, 0.0, 1.0]
    assert meta["converged"].tolist() == [True, False, True]
    assert meta["iterations"].tolist() == [0, 1, 1]


def test_nan_trial_fails_only_its_own_bracket():
    def f(x):
        return torch.where((x == 1) & torch.tensor([True, False]), torch.nan, x - 1)

    root, meta = find_root_chandrupatla(f, torch.zeros(2), torch.full((2,), 2.0))
    assert root[0].isnan() and root[1] == 1
    assert meta["converged"].tolist() == [False, True]
    with pytest.raises(AssertionError, match="bracket"):
        find_root_chandrupatla(lambda x: x.square() + 1, torch.tensor(-1.0), torch.tensor(1.0))


@pytest.mark.parametrize("device", devices)
def test_rotation_quantiles_round_trip_across_cdf_regimes(device):
    probabilities = torch.tensor(
        [1e-12, 1e-8, 0.01, 0.5, 0.95, 1 - 1e-8, 1 - 1e-12], dtype=torch.float64, device=device
    )
    scales = torch.tensor([1e-4, 0.05, 0.099999, 0.1, 0.100001, 1.0, 10.0], dtype=torch.float64, device=device)
    angle, meta = igSO3_inverse_cdf(probabilities[None, :], scales[:, None], return_rootfinder_metadata=True)
    assert meta["converged"].all() and ((0 <= angle) & (angle <= torch.pi)).all()
    assert (angle.diff(dim=-1) > 0).all()
    torch.testing.assert_close(igSO3_cdf(angle, scales[:, None]), probabilities.expand_as(angle), rtol=0, atol=2e-13)
