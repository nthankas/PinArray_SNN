"""The two learned models. Both map a grasp to a firmness estimate at every time step.

They share one layout so that the comparison is about the neuron type and the
input code, not the architecture: every pin is processed by the same small
recurrent network (it sees that pin's signal and the finger travel), the pins
are pooled, and a readout turns the pooled state into standardised log firmness.
Sharing weights across pins is what lets the models cope with fruit positions
they were not trained on.

    PinLSTM   input [B, T, 51] floats     -> [B, T]
    PinSNN    input [B, T, 102] spikes    -> [B, T]
"""
from __future__ import annotations

import snntorch as snn
import torch
from snntorch import surrogate
from torch import nn

from .data import pin_view


class PinLSTM(nn.Module):
    def __init__(self, n_pins: int, hidden: int):
        super().__init__()
        self.n_pins = n_pins
        self.lstm = nn.LSTM(2, hidden, batch_first=True)
        self.score = nn.Linear(hidden, 1)
        # Tanh, not ReLU: with ReLU a large step could switch every head unit off for good,
        # leaving a constant output that no longer trains.
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x, self.n_pins)                               # [B, T, P, 2]
        b, t, p, c = x.shape
        h, _ = self.lstm(x.transpose(1, 2).reshape(b * p, t, c))
        h = h.view(b, p, t, -1)
        weight = torch.softmax(self.score(h), dim=1)               # attention over pins, per time step
        return self.head((weight * h).sum(dim=1)).squeeze(-1)


class PinSNN(nn.Module):
    """Leaky integrate-and-fire network trained with a surrogate gradient.

    Per pin:  4 spike inputs -> LIF layer -> recurrent LIF layer   (weights shared across pins)
    Pooled:   mean of the pins' spikes -> LIF layer -> leaky integrator without a threshold,
              whose membrane potential is the output.

    The decay of every neuron is learned. Firmness shows up as how many force spikes
    arrive per travel spike, so some neurons have to remember for seconds; decays are
    therefore initialised spread out between `beta_range` (per 25 ms step).
    """

    def __init__(self, n_pins: int, hidden: int, beta_range=(0.8, 0.995)):
        super().__init__()
        self.n_pins, self.hidden = n_pins, hidden
        grad = surrogate.fast_sigmoid(slope=10)

        def lif():
            return snn.Leaky(beta=torch.empty(hidden).uniform_(*beta_range), learn_beta=True, spike_grad=grad)

        self.fc1, self.lif1 = nn.Linear(4, hidden), lif()
        self.fc2, self.rec2, self.lif2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden, bias=False), lif()
        self.fc3, self.lif3 = nn.Linear(hidden, hidden), lif()
        self.out = nn.Linear(hidden, 1)
        self.beta_out = nn.Parameter(torch.tensor(4.0))            # sigmoid(4) = 0.98

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x.float(), self.n_pins)                       # [B, T, P, 4]
        b, t, p, _ = x.shape
        x = x.reshape(b, t, p * 4).transpose(0, 1).reshape(t, b * p, 4)
        m1 = m2 = s2 = x.new_zeros(b * p, self.hidden)
        m3 = x.new_zeros(b, self.hidden)
        m_out = x.new_zeros(b)
        beta_out = torch.sigmoid(self.beta_out)
        outputs = []
        for step in range(t):
            s1, m1 = self.lif1(self.fc1(x[step]), m1)
            s2, m2 = self.lif2(self.fc2(s1) + self.rec2(s2), m2)
            s3, m3 = self.lif3(self.fc3(s2.view(b, p, -1).mean(dim=1)), m3)
            m_out = beta_out * m_out + self.out(s3).squeeze(-1)
            outputs.append(m_out)
        return torch.stack(outputs, dim=1)
