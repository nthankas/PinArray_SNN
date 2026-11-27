"""Analysis scripts: operation counts and the disturbed readings of the robustness test."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from models.data import snn_inputs  # noqa: E402
from models.nets import PinLSTM, PinSNN  # noqa: E402
from scripts.count_operations import (forward_counting, lstm_operations, snn_operations_dense,  # noqa: E402
                                      snn_operations_events, totals)
from scripts.robustness import dead_pin_readings, simulate_readings  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.dataset import generate_dataset  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture(scope="module")
def data(cfg):
    return generate_dataset(cfg, n_grasps=20)


def test_lstm_operations_by_hand():
    """Hidden 64, 2 inputs per pin, 50 pins, attention pooling: the model of experiment 03."""
    total = totals(lstm_operations(PinLSTM(50, 64)))
    gates = 50 * 4 * 64 * (2 + 64)                    # 844,800
    cell = 50 * 64                                    # input gate * candidate, added to the cell
    attention = 50 * 64 + 50 * 64                     # score, weighted sum
    head = 64 * 64 + 64
    assert total["mac"] == gates + cell + attention + head == 858_560
    assert total["mul"] == 50 * 2 * 64                # forget * cell, output * tanh(cell)
    assert total["other"] == 50 * 5 * 64 + 2 * 50 + 64
    assert total["energy_nJ"] == pytest.approx((4.6 * 858_560 + 3.7 * 6_400 + 0.9 * total["add"]) / 1000)


@pytest.mark.parametrize("options", [
    {"pool": "mean"}, {"pool": "attention"}, {"pool": "attention", "neuron": "adlif", "bias": False},
])
def test_forward_counting_equals_model(cfg, data, options):
    torch.manual_seed(0)
    model = PinSNN(50, 8, **options).eval()
    with torch.no_grad():
        for layer in (model.fc1, model.fc2, model.fc3):   # so that every layer spikes without training
            layer.weight.mul_(4.0)
    x = torch.as_tensor(snn_inputs(data, cfg)[:3, :150])
    out, counts = forward_counting(model, x)
    with torch.no_grad():
        assert torch.equal(out, model(x))
    # the spike counts add up to the rates the model reports itself
    for k, name in enumerate(("layer1", "layer2", "layer3")):
        assert counts[name].sum() > 0
        np.testing.assert_allclose(counts[name].sum(), float(model.neuron_rates[k].sum()) * 150 * 3 * (50 if k < 2 else 1),
                                   rtol=1e-4)
    assert counts["input"].sum() == x[..., :50].sum() + x[..., 51:101].sum() + 50 * (x[..., 50].sum() + x[..., 101].sum())
    assert (counts["pooled_active"] <= 8).all()


def test_event_count_never_exceeds_dense_weights(cfg, data):
    """With every neuron spiking at every step the event-driven synaptic count equals the dense weight count."""
    model = PinSNN(50, 8, pool="attention")
    ones = np.ones((1, 4))
    counts = {"input": 4 * 50 * ones, "layer1": 50 * 8 * ones, "layer2": 50 * 8 * ones, "layer3": 8 * ones,
              "pooled_active": 8 * ones}
    events = snn_operations_events(model, counts)
    weight = np.array([[0.0, 1.0, 0.0, 0.0]])            # one step that has a previous step
    spike = totals(events["spike-driven"], weight)
    dense = snn_operations_dense(model)
    synapses = sum(dense[k]["mac"] for k in ("layer 1 input weights", "layer 2 weights from layer 1",
                                             "layer 2 recurrent weights", "attention weighted sum of pin spikes"))
    resets = (2 * 50 + 1) * 8
    assert spike["add"] == synapses + 8 + resets         # + 8: layer 3 into the output
    assert totals(events["every step"], weight)["mac"] == 50 * 8 + 8 * 8      # attention score, layer 3 input


def test_dead_pins_and_resimulation(cfg, data):
    idx = data["test_idx"]
    readings, force = simulate_readings(cfg, data, idx)
    X = data["X"][idx]
    np.testing.assert_array_equal(readings, X[..., :-1])

    louder = copy.deepcopy(cfg)
    louder["sensor"]["noise_sigma_N"] *= 3.0
    extra = simulate_readings(louder, data, idx)[0] - readings
    valid = np.arange(X.shape[1])[None, :] < data["lengths"][idx][:, None]
    assert extra[valid].std() == pytest.approx(2.0 * cfg["sensor"]["noise_sigma_N"], rel=0.05)
    assert not extra[~valid].any()

    dead = np.zeros(X.shape[:1] + (50,), dtype=bool)
    dead[:, [3, 30]] = True
    lengths = data["lengths"][idx]
    quiet = dead_pin_readings(X, readings - force, lengths, dead, "no_response")
    stuck = dead_pin_readings(X, readings - force, lengths, dead, "stuck")
    for out in (quiet, stuck):
        np.testing.assert_array_equal(out[..., ~np.append(dead[0], False)], X[..., ~np.append(dead[0], False)])
        assert not out[~valid].any()
    np.testing.assert_allclose(quiet[..., 3], X[..., 3] - force[..., 3], atol=1e-6)
    assert (stuck[0, :lengths[0], 30] == X[0, 0, 30]).all()
