"""Learned models and their evaluation: inputs, pin symmetries, causality, the hand-written neuron, spike
recording, operation counts, the disturbed readings of the robustness test, the force for an accuracy."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis.compare import force_for_accuracy  # noqa: E402
from analysis.energy import totals  # noqa: E402
from analysis.latency import decide  # noqa: E402
from analysis.report import table  # noqa: E402
from analysis.robustness import dead_pin_readings  # noqa: E402
from models.data import cut_table, lstm_inputs, permute_pins, pin_symmetries, pin_view, snn_inputs  # noqa: E402
from models.nets import PinLSTM, PinSNN, neuron_step  # noqa: E402
from models.operations import lstm_operations, snn_operations_dense, snn_operations_events  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.dataset import generate_dataset, generate_grasp, sensor_part  # noqa: E402
from sim.geometry import pin_grid  # noqa: E402
from sim.geometry import pin_grid  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return copy.deepcopy(load_config())


@pytest.fixture(scope="module")
def data(cfg):
    return generate_dataset(cfg, n_grasps=40)


def test_inputs(cfg, data):
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)       # 3 pins: pin 1 at time 2 of grasp 0 sees
    assert torch.equal(pin_view(x, 3)[0, 2, 1], x[0, 2, [1, 5, 3, 7]])      # its ON and OFF, then travel ON and OFF
    x = lstm_inputs(data, cfg)
    assert x.shape == data["X"].shape and x.dtype == np.float32
    i = int(np.argmin(data["lengths"]))
    assert (x[i, data["lengths"][i]:] == 0).all()
    shifted = dict(data, X=data["X"].copy())
    shifted["X"][..., :50] += 2.0                                            # the per-pin offset does not matter
    np.testing.assert_allclose(lstm_inputs(shifted, cfg), x, atol=1e-4)
    cuts = cut_table(data, cfg["baseline"]["travel_fractions"])
    assert cuts.shape == (40, len(cfg["baseline"]["travel_fractions"])) and (np.diff(cuts, axis=1) >= 0).all()
    assert (cuts[:, 0] >= data["both_contact_idx"]).all() and (cuts[:, -1] == data["lengths"] - 1).all()


def test_pin_symmetries_are_mirrors(cfg):
    perms = pin_symmetries(cfg["gripper"]["pins_per_side"])
    assert perms.shape == (8, 50) and len({tuple(p) for p in perms}) == 8
    yz = pin_grid(cfg)
    yzf = np.concatenate([np.column_stack([yz, np.zeros(25)]), np.column_stack([yz, np.ones(25)])])
    for p in perms:         # every pin lands on a pin with the same |y| and |z|, and each finger moves as a whole
        np.testing.assert_allclose(np.abs(yzf[p][:, :2]), np.abs(yzf[:, :2]))
        assert sorted(p) == list(range(50)) and len(set(yzf[p][:25, 2])) == 1 and len(set(yzf[p][25:, 2])) == 1
    x = torch.randn(2, 5, 51)
    out = permute_pins(x, torch.as_tensor(perms[3]), 50)
    assert torch.equal(out[..., :50], x[..., perms[3]]) and torch.equal(out[..., 50], x[..., 50])


def test_snn_neuron_matches_snntorch():
    """The neuron written out in PinSNN gives the same spikes and gradients as snntorch.Leaky."""
    snn = pytest.importorskip("snntorch")       # the only place snntorch is used
    from snntorch import surrogate

    torch.manual_seed(0)
    model = PinSNN(50, 6)
    lif = snn.Leaky(beta=model.beta1.detach().clone(), learn_beta=True, spike_grad=surrogate.fast_sigmoid(slope=model.slope))
    current = (2.0 * torch.rand(60, 3, 6)).requires_grad_()
    m = s = w = mem = torch.zeros(3, 6)
    ours, theirs = [], []
    for step in range(60):
        m, s, w = neuron_step(m, s, w, current[step], model.beta1.clamp(0, 1), 0.0, 0.0, 0.0, model.slope)   # 0: plain lif
        spk, mem = lif(current[step], mem)
        ours.append(s)
        theirs.append(spk)
    ours, theirs = torch.stack(ours), torch.stack(theirs)
    assert 0.1 < ours.mean() < 0.9 and torch.equal(ours, theirs)
    np.testing.assert_allclose(torch.autograd.grad(ours.sum(), [current], retain_graph=True)[0],
                               torch.autograd.grad(theirs.sum(), [current])[0], atol=1e-6)


@pytest.mark.parametrize("kind,options", [
    ("lstm", {"pool": "attention"}), ("lstm", {"pool": "mean"}), ("snn", {"pool": "mean"}), ("snn", {"pool": "attention"}),
    ("snn", {"pool": "attention", "neuron": "adlif", "bias": False}),
])
def test_models_are_causal(cfg, data, kind, options):
    """The output at time t must not change when later inputs change."""
    torch.manual_seed(0)
    model = (PinLSTM if kind == "lstm" else PinSNN)(50, 8, **options).eval()
    x = torch.as_tensor((lstm_inputs if kind == "lstm" else snn_inputs)(data, cfg)[:2, :120])
    changed = x.clone()
    changed[:, 80:] = torch.flip(changed[:, 80:], dims=[2])
    with torch.no_grad():
        a, b = model(x), model(changed)
    assert a.shape == (2, 120)
    np.testing.assert_allclose(a[:, :80], b[:, :80], atol=1e-6)


@pytest.mark.parametrize("options", [{"pool": "mean"}, {"pool": "attention"}, {"pool": "attention", "neuron": "adlif", "bias": False}])
def test_spike_recording(cfg, data, options):
    """Recording leaves the output bit for bit unchanged, and its counts add up to the model's own rates."""
    torch.manual_seed(0)
    model = PinSNN(50, 8, **options).eval()
    with torch.no_grad():
        for layer in (model.fc1, model.fc2, model.fc3):   # so that every layer spikes without training
            layer.weight.mul_(4.0)
        x = torch.as_tensor(snn_inputs(data, cfg)[:3, :150])
        plain = model(x)
        model.record = True
        recorded = model(x)
    assert torch.equal(plain, recorded) and model.recorded.shape == (3, 150, 4) and (model.recorded[..., 3] <= 8).all()
    for k in range(3):
        assert model.recorded[..., k].sum() > 0
        np.testing.assert_allclose(model.recorded[..., k].sum(), float(model.neuron_rates[k].sum()) * 150 * 3 * (50 if k < 2 else 1),
                                   rtol=1e-4)


def test_operation_counts():
    """LSTM by hand (hidden 64, 2 inputs, attention: experiment 03); SNN events with every neuron spiking = dense weights."""
    total = totals(lstm_operations(PinLSTM(50, 64)))
    gates, cell, attention, head = 50 * 4 * 64 * (2 + 64), 50 * 64, 2 * 50 * 64, 64 * 64 + 64
    assert total["mac"] == gates + cell + attention + head == 858_560
    assert total["mul"] == 50 * 2 * 64 and total["other"] == 50 * 5 * 64 + 2 * 50 + 64
    assert total["energy_nJ"] == pytest.approx((4.6 * 858_560 + 3.7 * 6_400 + 0.9 * total["add"]) / 1000)
    model, ones = PinSNN(50, 8, pool="attention"), np.ones((1, 4))
    events = snn_operations_events(model, {"input": 4 * 50 * ones, "layer1": 50 * 8 * ones, "layer2": 50 * 8 * ones,
                                           "layer3": 8 * ones, "pooled_active": 8 * ones})
    weight = np.array([[0.0, 1.0, 0.0, 0.0]])            # one step that has a previous step
    dense = snn_operations_dense(model)
    synapses = sum(dense[k]["mac"] for k in ("layer 1 input weights", "layer 2 weights from layer 1",
                                             "layer 2 recurrent weights", "attention weighted sum of pin spikes"))
    assert totals(events["spike-driven"], weight)["add"] == synapses + 8 + (2 * 50 + 1) * 8     # + layer 3 out, resets
    assert totals(events["every step"], weight)["mac"] == 50 * 8 + 8 * 8      # attention score, layer 3 input


def test_evaluation_helpers(cfg, data):
    """The regenerated sensor part is the readings minus the sensed force, more noise adds only noise, dead pins lose
    their force; the force for an accuracy is read off the line; tables align."""
    idx, louder = data["test_idx"], copy.deepcopy(cfg)
    sensor, X = sensor_part(cfg, data, idx), data["X"][idx]
    for j in (0, len(idx) - 1):
        g = generate_grasp(cfg, int(idx[j]), "test", pin_grid(cfg))
        np.testing.assert_allclose(sensor[j, :len(g["force"])], g["force"] - g["force_clean"], atol=1e-5)
    force = X[..., :-1] - sensor
    louder["sensor"]["noise_sigma_N"] *= 3.0
    extra = sensor_part(louder, data, idx) - sensor
    valid = np.arange(X.shape[1])[None, :] < data["lengths"][idx][:, None]
    assert extra[valid].std() == pytest.approx(2.0 * cfg["sensor"]["noise_sigma_N"], rel=0.05) and not extra[~valid].any()
    dead = np.zeros(X.shape[:1] + (50,), dtype=bool)
    dead[:, [3, 30]] = True
    out, live = dead_pin_readings(X, sensor, dead), ~np.append(dead[0], False)
    np.testing.assert_array_equal(out[..., live], X[..., live])
    np.testing.assert_allclose(out[..., 3], X[..., 3] - force[..., 3], atol=1e-6)
    assert not out[~valid].any()
    force, acc = np.array([1.0, 2.0, 3.0]), np.array([70.0, 80.0, 90.0])
    assert force_for_accuracy(force, acc, 60.0) == 1.0 and force_for_accuracy(force, acc, 85.0) == pytest.approx(2.5)
    assert np.isnan(force_for_accuracy(force, acc, 95.0))
    assert table(["a", "bb"], [["xyz", 1]]).splitlines() == ["a    bb", "xyz   1"]


def test_stopping_rule():
    """A method decides where its class has held for K steps in a row, else at its last valid step."""
    classes = np.array([[0, 1, 1, 1, 2], [2, 2, 0, 0, 0], [1, 0, 1, 1, 1]])
    valid = np.array([[True] * 5, [True] * 5, [True, True, True, True, False]])
    assert decide(classes, valid, 2).tolist() == [2, 1, 3]
    assert decide(classes, valid, 3).tolist() == [3, 4, 3]       # row 3 would settle at step 4, past its end
