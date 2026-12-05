"""The two learned models, PinLSTM ([B, T, 51] readings) and PinSNN ([B, T, 102] spikes), both -> [B, T].

They share one layout, so the comparison is about the neuron and the input code: the same small
recurrent network runs on every pin (its signal plus the travel), which lets the models cope with
fruit positions they were not trained on; the pins are pooled ("attention": a weighted average
whose weights the model computes, "mean") and a readout gives the standardised log firmness.
"""
from __future__ import annotations

import torch
from torch import nn

from .data import pin_view


def load_model(kind: str, weights, n_pins: int, device: str):
    """(model in eval mode, target mean, target std) from saved weights. The layout is read from the
    weights, because the configs of the older experiments do not list all of it."""
    saved = torch.load(weights, map_location=device)
    state = saved["state_dict"]
    pool = "attention" if "score.weight" in state else "mean"
    if kind == "snn":
        model = PinSNN(n_pins, state["fc1.weight"].shape[0], pool, "adlif" if "adapt_rho" in state else "lif",
                       "fc1.bias" in state, channels=state["fc1.weight"].shape[1],
                       threshold="learned" if "threshold" in state else "fixed")
    else:
        model = PinLSTM(n_pins, state["lstm.weight_hh_l0"].shape[1], state["lstm.weight_ih_l0"].shape[1], pool)
    model.load_state_dict(state)
    return model.to(device).eval(), float(saved["target_mean"]), float(saved["target_std"])


class PinLSTM(nn.Module):
    def __init__(self, n_pins: int, hidden: int, channels: int = 2, pool: str = "attention", dropout: float = 0.0):
        """channels: inputs per pin, 2 for readings (reading, travel), 4 for spikes (see pin_view)."""
        super().__init__()
        self.n_pins = n_pins
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)                            # on the LSTM outputs, training only
        self.score = nn.Linear(hidden, 1) if pool == "attention" else None
        # Tanh, not ReLU: with ReLU a large step could switch every head unit off for good.
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x.float(), self.n_pins)                       # [B, T, P, channels]
        b, t, p, c = x.shape
        h, _ = self.lstm(x.transpose(1, 2).reshape(b * p, t, c))
        h = self.drop(h).view(b, p, t, -1)
        if self.score is None:
            pooled = h.mean(dim=1)
        else:
            pooled = (torch.softmax(self.score(h), dim=1) * h).sum(dim=1)
        return self.head(pooled).squeeze(-1)


class _Spike(torch.autograd.Function):
    """Step function forward; backward the fast-sigmoid surrogate, grad / (1 + slope |u|)^2."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, slope: float) -> torch.Tensor:
        ctx.save_for_backward(u)
        ctx.slope = slope
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (u,) = ctx.saved_tensors
        return grad / (ctx.slope * u.abs() + 1.0) ** 2, None


def neuron_step(m, s, w, current, beta, rho, gain_m, gain_s, slope: float, thr=1.0):
    """One time step of a layer: (potential, spike, adaptation) from the previous ones and the input current.
    w is subtracted scaled by the leak (1 - beta): a steady input I then settles at I / ((1 - beta)(1 + a))
    instead of I / (1 - beta), at most halved, as in the paper."""
    m = beta * m + current - thr * s.detach()
    m = m - (1 - beta) * w
    s = _Spike.apply(m - thr, slope)
    return m, s, rho * w + gain_m * m + gain_s * s


train_step = neuron_step        # scripts/train.py --compile replaces it; evaluation always runs neuron_step itself


class PinSNN(nn.Module):
    """Leaky integrate-and-fire network trained with a surrogate gradient: per pin (shared weights)
    4 spike inputs (or, channels=2, its reading and the travel as input current) -> LIF layer -> recurrent LIF layer; the pooled layer-2 spikes -> LIF layer ->
    a leaky integrator without threshold, whose potential is the output.

    The neuron is written out because snntorch.Leaky at every step was several times slower;
    tests/test_models.py checks that it computes the same. Decays are learned and start spread
    over `beta_range` per step, because some neurons have to remember for seconds. "adlif" adds
    a slower adaptation variable w, (1 - beta) w subtracted each step, w <- rho w + (1 - rho)(a
    potential + b spike) (Baronig et al., Nature Communications 2025). bias False: neurons only
    fire in response to spikes. With `record` set, an evaluation pass stores `recorded` [B, T, 4]:
    spikes of layers 1, 2 (summed over pins) and 3, and the layer-2 neuron indices that spiked on any pin.
    """

    def __init__(self, n_pins: int, hidden: int, pool: str = "mean", neuron: str = "lif", bias: bool = True,
                 beta_range=(0.8, 0.995), slope: float = 10.0, channels: int = 4, threshold: str = "fixed"):
        super().__init__()
        self.n_pins, self.hidden, self.slope = n_pins, hidden, slope
        self.record = False

        def beta():
            return nn.Parameter(torch.empty(hidden).uniform_(*beta_range))

        self.fc1, self.beta1 = nn.Linear(channels, hidden, bias=bias), beta()
        self.fc2, self.rec2 = nn.Linear(hidden, hidden, bias=bias), nn.Linear(hidden, hidden, bias=False)
        self.beta2 = beta()
        self.fc3, self.beta3 = nn.Linear(hidden, hidden, bias=bias), beta()
        self.out = nn.Linear(hidden, 1)
        self.beta_out = nn.Parameter(torch.tensor(4.0))            # sigmoid(4) = 0.98
        self.score = nn.Linear(hidden, 1) if pool == "attention" else None
        self.adaptive = neuron == "adlif"
        if threshold == "learned":                                # per neuron, start at 1; a spike resets by it
            self.threshold = nn.Parameter(torch.ones(3, hidden))
        if self.adaptive:                                          # one row per spiking layer
            # rho 0.967..0.9975: the adaptation forgets over about 30 to 400 steps (0.75 to 10 s)
            self.adapt_rho = nn.Parameter(torch.empty(3, hidden).uniform_(0.967, 0.9975))
            self.adapt_a = nn.Parameter(torch.empty(3, hidden).uniform_(0.0, 1.0))
            self.adapt_b = nn.Parameter(torch.empty(3, hidden).uniform_(0.0, 2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = pin_view(x.float(), self.n_pins)                       # [B, T, P, 4], or 2 for readings
        b, t, p, c = x.shape
        x = x.transpose(0, 1).reshape(t, b * p, c)
        betas = [beta.clamp(0, 1) for beta in (self.beta1, self.beta2, self.beta3)]
        rho = gain_m = gain_s = x.new_zeros(3, 1)                  # lif: no adaptation, w stays 0
        if self.adaptive:
            rho = self.adapt_rho.clamp(0, 1)
            gain_m, gain_s = (1 - rho) * self.adapt_a.clamp(0, 1), (1 - rho) * self.adapt_b.clamp(0, 2)

        thr = self.threshold.clamp(min=0.1) if hasattr(self, "threshold") else [1.0] * 3

        def layer(i: int, currents: torch.Tensor, rec: nn.Module | None = None, potentials: bool = False):
            """Spikes [T, rows, hidden] of spiking layer i driven by currents [T, rows, hidden] (and its
            potentials, if asked for; else None).
            The layers run one after another over all steps, so the input from the layer below is one matrix
            product; only the recurrent input is computed step by step. unbind, not currents[step]: indexing in
            the loop makes the backward pass build a full-size array of zeros at every step."""
            m = s = w = currents.new_zeros(currents.shape[1:])         # potential, last spike, adaptation
            step = train_step if self.training else neuron_step
            ms, ss = [], []
            for current in currents.unbind(0):
                if rec is not None:
                    current = current + rec(s)
                m, s, w = step(m, s, w, current, betas[i], rho[i], gain_m[i], gain_s[i], self.slope, thr[i])
                ss.append(s)
                if potentials:
                    ms.append(m)
            return torch.stack(ms) if potentials else None, torch.stack(ss)

        _, s1 = layer(0, self.fc1(x))
        m2, s2 = layer(1, self.fc2(s1), self.rec2, potentials=self.score is not None)
        s2_pins = s2.view(t, b, p, -1)
        if self.score is None:
            pooled = s2_pins.mean(dim=2)
        else:
            pooled = (torch.softmax(self.score(m2).view(t, b, p, 1), dim=2) * s2_pins).sum(dim=2)
        _, s3 = layer(2, self.fc3(pooled))
        current, beta_out = self.out(s3).squeeze(-1), torch.sigmoid(self.beta_out)
        m_out, outputs = current.new_zeros(b), []
        for c in current.unbind(0):
            m_out = beta_out * m_out + c
            outputs.append(m_out)
        if not self.training:                                       # count spikes when evaluating
            # spikes per step of each neuron, averaged over this batch (layers 1 and 2: and over pins)
            self.neuron_rates = [s1.sum(dim=(0, 1)) / (t * b * p), s2.sum(dim=(0, 1)) / (t * b * p),
                                 s3.sum(dim=(0, 1)) / (t * b)]
            if self.record:
                self.recorded = torch.stack([s1.view(t, b, -1).sum(2), s2.view(t, b, -1).sum(2), s3.sum(2),
                                             (s2_pins.sum(2) > 0).sum(2).to(s1.dtype)], dim=2).transpose(0, 1)
        return torch.stack(outputs, dim=1)
