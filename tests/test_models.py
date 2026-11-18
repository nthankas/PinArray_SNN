"""Learned models: input building, pin symmetries, causality."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from models.data import cut_table, lstm_inputs, permute_pins, pin_symmetries, pin_view, snn_inputs  # noqa: E402
from models.nets import PinLSTM, PinSNN  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.dataset import generate_dataset  # noqa: E402
from sim.geometry import pin_grid  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture(scope="module")
def data(cfg):
    return generate_dataset(cfg, n_grasps=40)


def test_pin_view():
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)       # 3 pins, k = 2
    v = pin_view(x, 3)
    assert v.shape == (2, 3, 3, 4)
    # pin 1 at time 2 of grasp 0: its ON and OFF channels, then travel ON and OFF
    np.testing.assert_array_equal(v[0, 2, 1], x[0, 2, [1, 5, 3, 7]])


def test_pin_symmetries_are_mirrors(cfg):
    perms = pin_symmetries(cfg["gripper"]["pins_per_side"])
    assert perms.shape == (8, 50) and len({tuple(p) for p in perms}) == 8
    yz = pin_grid(cfg)
    yzf = np.concatenate([np.column_stack([yz, np.zeros(25)]), np.column_stack([yz, np.ones(25)])])
    for p in perms:
        assert sorted(p) == list(range(50))
        moved = yzf[p]
        # every pin lands on a pin with the same |y| and |z|, and each finger moves as a whole
        np.testing.assert_allclose(np.abs(moved[:, :2]), np.abs(yzf[:, :2]))
        assert len(set(moved[:25, 2])) == 1 and len(set(moved[25:, 2])) == 1
    x = torch.randn(2, 5, 51)
    out = permute_pins(x, torch.as_tensor(perms[3]), 50)
    np.testing.assert_array_equal(out[..., :50], x[..., perms[3]])
    np.testing.assert_array_equal(out[..., 50], x[..., 50])


def test_lstm_inputs_ignore_pin_offset(cfg, data):
    x = lstm_inputs(data, cfg)
    assert x.shape == data["X"].shape and x.dtype == np.float32
    i = int(np.argmin(data["lengths"]))
    assert (x[i, data["lengths"][i]:] == 0).all()
    shifted = dict(data, X=data["X"].copy())
    shifted["X"][..., :50] += 2.0
    np.testing.assert_allclose(lstm_inputs(shifted, cfg), x, atol=1e-4)


def test_cuts_increase_with_travel(cfg, data):
    cuts = cut_table(data, cfg["baseline"]["travel_fractions"])
    assert cuts.shape == (40, 5)
    assert (np.diff(cuts, axis=1) >= 0).all()
    assert (cuts[:, 0] >= data["both_contact_idx"]).all() and (cuts[:, -1] == data["lengths"] - 1).all()


@pytest.mark.parametrize("kind", ["lstm", "snn"])
def test_models_are_causal(cfg, data, kind):
    """The output at time t must not change when later inputs change."""
    torch.manual_seed(0)
    if kind == "lstm":
        model, x = PinLSTM(50, 8), torch.as_tensor(lstm_inputs(data, cfg)[:2, :120])
    else:
        model, x = PinSNN(50, 8), torch.as_tensor(snn_inputs(data, cfg)[:2, :120])
    model.eval()
    changed = x.clone()
    changed[:, 80:] = torch.flip(changed[:, 80:], dims=[2])
    with torch.no_grad():
        a, b = model(x), model(changed)
    assert a.shape == (2, 120)
    np.testing.assert_allclose(a[:, :80], b[:, :80], atol=1e-6)
