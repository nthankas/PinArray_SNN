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

import torch
from torch import nn

from .data import pin_view


class PinLSTM(nn.Module):
    def __init__(self, n_pins: int, hidden: int, channels: int = 2, pool: str = "attention"):
        """channels: inputs per pin. 2 for readings (reading, travel), 4 for spikes (see pin_view).

        pool: how the pins are combined at each time step. "attention": a weighted average
        whose weights the model computes from each pin's state, so it can concentrate on
        the pins that touch the fruit. "mean": the plain average over all pins.
        """
        super().__init__()
        if pool not in ("attention", "mean"):
            raise ValueError(f"unknown pool {pool!r}")
        self.n_pins = n_pins
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.score = nn.Linear(hidden, 1) if pool == "attention" else None
        # Tanh, not ReLU: with ReLU a large step could switch every head unit off for good,
        # leaving a constant output that no longer trains.
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x.float(), self.n_pins)                       # [B, T, P, channels]
        b, t, p, c = x.shape
        h, _ = self.lstm(x.transpose(1, 2).reshape(b * p, t, c))
        h = h.view(b, p, t, -1)
        if self.score is None:
            pooled = h.mean(dim=1)
        else:
            weight = torch.softmax(self.score(h), dim=1)           # one weight per pin, per time step; sum to 1
            pooled = (weight * h).sum(dim=1)
        return self.head(pooled).squeeze(-1)


class _Spike(torch.autograd.Function):
    """Step function forward; backward it passes the gradient scaled by 1 / (1 + slope |u|)^2.

    A step has zero slope almost everywhere, so nothing could be learned through it. The
    replacement slope (fast sigmoid) is largest for neurons close to their threshold.
    """

    @staticmethod
    def forward(ctx, u: torch.Tensor, slope: float) -> torch.Tensor:
        ctx.save_for_backward(u)
        ctx.slope = slope
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (u,) = ctx.saved_tensors
        return grad / (ctx.slope * u.abs() + 1.0) ** 2, None


class PinSNN(nn.Module):
    """Leaky integrate-and-fire network trained with a surrogate gradient.

    Per pin:  4 spike inputs -> LIF layer -> recurrent LIF layer   (weights shared across pins)
    Pooled:   average of the pins' spikes -> LIF layer -> leaky integrator without a threshold,
              whose membrane potential is the output.

    pool: "mean" averages the spikes of all pins. "attention" is a weighted average, as in
    PinLSTM: each pin's weight comes from the potentials of its layer-2 neurons, and the
    weights of a time step sum to 1. That needs a division across pins, which is not a
    plain spiking operation, so it would need its own circuit on neuromorphic hardware.

    The decay of every neuron is learned. Firmness shows up as how many force spikes
    arrive per travel spike, so some neurons have to remember for seconds; decays are
    therefore initialised spread out between `beta_range` (per 25 ms step).

    The neuron is written out here instead of calling snntorch.Leaky at every time step,
    which was several times slower. It computes the same thing (tests/test_models.py
    checks it against snntorch): threshold 1, a neuron that spiked has 1 subtracted from
    its potential on the next step, and the backward pass uses the fast-sigmoid surrogate.

    neuron: "lif" is that plain neuron. "adlif" gives every neuron a second, slower
    variable w (adaptation); (1 - beta) * w is subtracted from its potential each step:
        w <- rho * w + (1 - rho) * (a * potential + b * spike)
    It rises when the neuron is driven or fires and decays slowly, so it holds a longer
    memory than the potential alone. rho, a and b are learned per neuron. This follows
    the adaptive LIF of Baronig et al. (Nature Communications 2025), including computing w
    from the potential of the same step; it has not been checked against their code.

    bias: False removes the constant input of the three spiking layers, so a neuron can
    only fire in response to spikes. With biases, an untrained network fires just as
    much with no input at all.
    """

    def __init__(self, n_pins: int, hidden: int, pool: str = "mean", neuron: str = "lif", bias: bool = True,
                 beta_range=(0.8, 0.995), slope: float = 10.0):
        super().__init__()
        if pool not in ("attention", "mean"):
            raise ValueError(f"unknown pool {pool!r}")
        if neuron not in ("lif", "adlif"):
            raise ValueError(f"unknown neuron {neuron!r}")
        self.n_pins, self.hidden, self.slope = n_pins, hidden, slope

        def beta():
            return nn.Parameter(torch.empty(hidden).uniform_(*beta_range))

        self.fc1, self.beta1 = nn.Linear(4, hidden, bias=bias), beta()
        self.fc2, self.rec2 = nn.Linear(hidden, hidden, bias=bias), nn.Linear(hidden, hidden, bias=False)
        self.beta2 = beta()
        self.fc3, self.beta3 = nn.Linear(hidden, hidden, bias=bias), beta()
        self.out = nn.Linear(hidden, 1)
        self.beta_out = nn.Parameter(torch.tensor(4.0))            # sigmoid(4) = 0.98
        self.score = nn.Linear(hidden, 1) if pool == "attention" else None
        self.adaptive = neuron == "adlif"
        if self.adaptive:                                          # one row per spiking layer
            # rho 0.967..0.9975: the adaptation forgets over about 30 to 400 time steps (0.75 to 10 s)
            self.adapt_rho = nn.Parameter(torch.empty(3, hidden).uniform_(0.967, 0.9975))
            self.adapt_a = nn.Parameter(torch.empty(3, hidden).uniform_(0.0, 1.0))
            self.adapt_b = nn.Parameter(torch.empty(3, hidden).uniform_(0.0, 2.0))

    def spike(self, mem: torch.Tensor) -> torch.Tensor:
        """1 where the potential is above the threshold of 1, else 0."""
        return _Spike.apply(mem - 1.0, self.slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x.float(), self.n_pins)                       # [B, T, P, 4]
        b, t, p, _ = x.shape
        x = x.reshape(b, t, p * 4).transpose(0, 1).reshape(t, b * p, 4)
        # Layer 1 input for all time steps at once. unbind, not in1[step]: indexing inside the
        # loop makes the backward pass build a full-size array of zeros at every step.
        in1 = self.fc1(x).unbind(0)
        betas = [beta.clamp(0, 1) for beta in (self.beta1, self.beta2, self.beta3)]
        beta_out = torch.sigmoid(self.beta_out)
        m1 = s1 = w1 = m2 = s2 = w2 = x.new_zeros(b * p, self.hidden)   # potentials, last step's spikes, adaptation
        m3 = s3 = w3 = x.new_zeros(b, self.hidden)
        m_out = x.new_zeros(b)
        if self.adaptive:
            rho = self.adapt_rho.clamp(0, 1)
            gain_m, gain_s = (1 - rho) * self.adapt_a.clamp(0, 1), (1 - rho) * self.adapt_b.clamp(0, 2)
            # w is subtracted scaled by the neuron's leak (1 - beta). A steady input I then settles at
            # I / ((1 - beta) * (1 + a)) instead of I / (1 - beta): at most halved, as in the paper.
            leaks = [1 - beta for beta in betas]

        def neuron(layer: int, current, m, s, w):
            """One time step of one layer: returns its new potential, spikes and adaptation."""
            # potential = decayed potential + input - 1 if it spiked on the last step
            m = betas[layer] * m + current - s.detach()
            if not self.adaptive:
                return m, self.spike(m), w
            m = m - leaks[layer] * w
            s = self.spike(m)
            return m, s, rho[layer] * w + gain_m[layer] * m + gain_s[layer] * s

        outputs = []
        count = not self.training                                  # count spikes when evaluating
        n1 = n2 = n3 = 0.0
        for step in range(t):
            m1, s1, w1 = neuron(0, in1[step], m1, s1, w1)
            m2, s2, w2 = neuron(1, self.fc2(s1) + self.rec2(s2), m2, s2, w2)
            if self.score is None:
                pooled = s2.view(b, p, -1).mean(dim=1)
            else:
                weight = torch.softmax(self.score(m2).view(b, p, 1), dim=1)
                pooled = (weight * s2.view(b, p, -1)).sum(dim=1)
            m3, s3, w3 = neuron(2, self.fc3(pooled), m3, s3, w3)
            m_out = beta_out * m_out + self.out(s3).squeeze(-1)
            outputs.append(m_out)
            if count:
                n1, n2, n3 = n1 + s1.sum(dim=0), n2 + s2.sum(dim=0), n3 + s3.sum(dim=0)
        if count:
            # spikes per time step of each neuron, averaged over this batch (layers 1 and 2: and over pins)
            self.neuron_rates = [n1 / (t * b * p), n2 / (t * b * p), n3 / (t * b)]
        return torch.stack(outputs, dim=1)
