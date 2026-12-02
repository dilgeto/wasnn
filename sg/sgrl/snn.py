"""Spiking actor with surrogate gradients, built on snnTorch.

The policy is *feed-forward in environment time*: at each environment step the observation is
converted into current (direct encoding, an analogue linear layer), `steps` steps
of the neuron dynamics are simulated from a resting initial state and the action comes from a non-spiking
leaky integrator (LI) that reads the last layer. The gradient goes through the `steps` steps (BPTT) and the
step function of each spike is replaced in the backward pass by a snnTorch surrogate gradient.

Neuron: `snn.Leaky` (single-state LIF, reset to zero). All linear layers are `NoisyLinear`
(sgrl/noise.py), so memristor noise can be injected without touching the actor.
"""
from __future__ import annotations

from typing import Optional, Sequence

import snntorch as snn
import torch
from snntorch import surrogate as _sg
from torch import nn

from .noise import NoisyLinear

NEURONS = ("lif",)
# (`snntorch.surrogate.sigmoid` is omitted: its backward gives NaN when exp(-slope·x) overflows with very negative x)
SURROGATES = ("fast_sigmoid", "atan", "triangular", "straight_through")

# Surrogate sharpness: `slope` in fast_sigmoid (SuperSpike's derivative), `alpha` in atan;
# triangular and straight-through do not use it.
DEFAULT_ALPHA = {"fast_sigmoid": 25.0, "atan": 2.0, "triangular": None, "straight_through": None}
# Membrane constant of the hidden layers and of the readout: β = exp(-dt/τ) with dt = 1 ms.
DEFAULT_BETA, READOUT_BETA = 0.9, 0.8
# Scale of the current the neurons receive, so that at initialisation they fire at a
# reasonable rate (see scripts/probe_rates.py): (input layer, analogue; spike-fed layers).
# The current is also multiplied by (1-β) so that the resting potential is the current.
DEFAULT_GAIN = (10.0, 40.0)


def surrogate_fn(name: str, alpha: Optional[float] = None):
    if name not in SURROGATES:
        raise ValueError(f"surrogate {name!r}; options: {SURROGATES}")
    alpha = DEFAULT_ALPHA[name] if alpha is None else alpha
    if name == "fast_sigmoid":
        return _sg.fast_sigmoid(slope=alpha)
    if name == "atan":
        return _sg.atan(alpha=alpha)
    if name == "triangular":
        return _sg.triangular()
    return _sg.straight_through_estimator()


class SpikingPopulation(nn.Module):
    """Population of `size` LIF neurons without synapses of their own: receives current, returns spikes."""

    def __init__(self, size: int, surrogate: str = "fast_sigmoid", alpha: Optional[float] = None,
                 beta: float = DEFAULT_BETA):
        super().__init__()
        self.size, self.beta = size, beta
        self.cell = snn.Leaky(beta=beta, spike_grad=surrogate_fn(surrogate, alpha), reset_mechanism="zero")

    @staticmethod
    def initial_state(current: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(current)

    def forward(self, current: torch.Tensor, mem: torch.Tensor):
        return self.cell(current, mem)


class SNNActor(nn.Module):
    """obs -> (mean of the action, per-layer firing rates). The deviation is separate (PPO)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (64, 64),
        neuron: str = "lif",
        steps: int = 16,
        surrogate: str = "fast_sigmoid",
        alpha: Optional[float] = None,
        beta: float = DEFAULT_BETA,
        in_gain: Optional[float] = None,
        hid_gain: Optional[float] = None,
    ):
        super().__init__()
        if neuron not in NEURONS:
            raise ValueError(f"neuron {neuron!r}; options: {NEURONS}")
        self.steps, self.neuron = steps, neuron
        d_in, d_hid = DEFAULT_GAIN
        in_gain = d_in if in_gain is None else in_gain
        hid_gain = d_hid if hid_gain is None else hid_gain
        sizes = [obs_dim, *hidden]
        self.fcs = nn.ModuleList(NoisyLinear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.pops = nn.ModuleList(SpikingPopulation(h, surrogate, alpha, beta) for h in hidden)
        self.out = NoisyLinear(hidden[-1], act_dim)
        # Readout: non-spiking leaky integrator (membrane potential, no reset), averaged over time.
        self.readout = snn.Leaky(beta=READOUT_BETA, threshold=1e6, reset_mechanism="none", surrogate_disable=True)
        self.in_gain, self.hid_gain = float(in_gain) * (1 - beta), float(hid_gain) * (1 - beta)
        self.out_gain = 1 - READOUT_BETA
        with torch.no_grad():
            self.out.weight.mul_(0.1)  # initial actions near 0, as in RLTools' PPO
            self.out.bias.zero_()

    def forward(self, obs: torch.Tensor):
        # Effective weights once per call (with memristor noise, one read per forward).
        ws = [fc.effective_weight() for fc in self.fcs]
        w_out = self.out.effective_weight()
        # Direct encoding: the same analogue current is injected at every time step.
        drive = torch.nn.functional.linear(obs, ws[0], self.fcs[0].bias) * self.in_gain
        mems = [None] * len(self.pops)
        ro_mem = torch.zeros(obs.shape[0], self.out.out_features, device=obs.device, dtype=obs.dtype)
        ro_sum = torch.zeros_like(ro_mem)
        spike_counts = [torch.zeros((), device=obs.device, dtype=obs.dtype) for _ in self.pops]
        for _ in range(self.steps):
            x = drive
            for k, pop in enumerate(self.pops):
                if mems[k] is None:
                    mems[k] = pop.initial_state(x)
                z, mems[k] = pop(x, mems[k])
                spike_counts[k] = spike_counts[k] + z.detach().mean()
                if k + 1 < len(self.pops):
                    x = torch.nn.functional.linear(z, ws[k + 1], self.fcs[k + 1].bias) * self.hid_gain
                else:
                    x = z
            _, ro_mem = self.readout(torch.nn.functional.linear(x, w_out, self.out.bias) * self.out_gain, ro_mem)
            ro_sum = ro_sum + ro_mem
        rates = torch.stack(spike_counts) / self.steps
        return ro_sum / self.steps, rates
