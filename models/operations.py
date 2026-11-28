"""Operations per time step of the two networks, by part: {part: {operation type: count}}.

Types: mac = multiply and add, mul, add (a synaptic event is one add), cmp = threshold
comparison, other = exp, division, sigmoid and tanh. The SNN is counted dense (every weight
matrix multiplied out at every step, as on a CPU or GPU) and event-driven, from the spikes that
PinSNN records with `record` set: a spike costs one addition per synapse it reaches, and what is
not spike-driven (attention, decay, threshold comparison, adaptation, layer 3's graded input,
biases) is counted in full at every step.
"""
from __future__ import annotations

import numpy as np


def _pooling(model, p: int, h: int, what: str) -> dict:
    if model.score is None:
        return {"mean over pins": {"add": p * h, "mul": h}}
    return {"attention score": {"mac": p * h, "add": p}, "attention softmax over pins": {"other": 2 * p, "add": p - 1},
            f"attention weighted sum of pin {what}": {"mac": p * h}}


def lstm_operations(model) -> dict:
    p, h, c = model.n_pins, model.lstm.hidden_size, model.lstm.input_size
    return {"gates, input weights": {"mac": p * 4 * h * c}, "gates, recurrent weights": {"mac": p * 4 * h * h},
            "gate biases": {"add": p * 4 * h}, "gate sigmoid and tanh": {"other": p * 5 * h},
            # cell = forget * cell + input * candidate (1 mul, 1 MAC), hidden = output * tanh(cell) (1 mul)
            "cell and hidden state update": {"mac": p * h, "mul": p * 2 * h},
            **_pooling(model, p, h, "states"), "readout head": {"mac": h * h + h, "add": h + 1, "other": h}}


def snn_operations_dense(model) -> dict:
    p, h = model.n_pins, model.hidden
    neurons = (2 * p + 1) * h
    parts = {"layer 1 input weights": {"mac": p * 4 * h}, "layer 2 weights from layer 1": {"mac": p * h * h},
             "layer 2 recurrent weights": {"mac": p * h * h}, **_pooling(model, p, h, "spikes"),
             "layer 3 weights": {"mac": h * h}, "output weights, decay and bias": {"mac": h, "mul": 1, "add": 1},
             "potential decay": {"mul": neurons}, "reset after a spike": {"add": neurons},
             "threshold comparison": {"cmp": neurons}}
    if model.adaptive:      # potential -= leak * w (MAC); w = rho w (mul) + gain_m potential (MAC) + gain_s spike (MAC)
        parts["adaptation variable"] = {"mac": 3 * neurons, "mul": neurons}
    if model.fc1.bias is not None:
        parts["biases of the spiking layers"] = {"add": neurons}
    return parts


def snn_operations_events(model, counts: dict) -> dict:
    """{"spike-driven": parts, "every step": parts}; counts holds [B, T] spikes per grasp and step of
    the input (as the pin networks see it), the three layers, and pooled_active (see PinSNN)."""
    p, h = model.n_pins, model.hidden
    neurons = (2 * p + 1) * h
    n_in, n1, n2, n3 = (counts[k] for k in ("input", "layer1", "layer2", "layer3"))

    def previous(n):                                    # recurrent input and resets use the last step's spikes
        return np.concatenate([np.zeros_like(n[:, :1]), n[:, :-1]], axis=1)

    spike = {"input spikes into layer 1": {"add": n_in * h}, "layer 1 spikes into layer 2": {"add": n1 * h},
             "layer 2 spikes, recurrent": {"add": previous(n2) * h}, "layer 2 spikes into the pooled vector": {"add": n2},
             "layer 3 spikes into the output": {"add": n3},
             "reset after a spike": {"add": previous(n1) + previous(n2) + previous(n3)}}
    if model.adaptive:
        spike["adaptation, spike term"] = {"add": n1 + n2 + n3}
    always = ({"attention score (all layer-2 potentials)": {"mac": p * h, "add": p},
               "attention softmax over pins": {"other": 2 * p, "add": p - 1}} if model.score is not None
              else {"mean over pins: scaling by 1 / pins": {"mul": h}})
    always["layer 3 input (graded values, true multiplies)"] = {"mac": counts["pooled_active"] * h}
    always["potential decay"] = {"mul": neurons + 1}                          # + 1: the output integrator
    always["threshold comparison"] = {"cmp": neurons}
    if model.adaptive:
        always["adaptation variable, decay and potential terms"] = {"mac": 2 * neurons, "mul": neurons}
    always["biases"] = {"add": (neurons if model.fc1.bias is not None else 0) + 1}   # + 1: the output bias
    return {"spike-driven": spike, "every step": always}
