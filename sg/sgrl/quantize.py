"""Post-training quantization (PTQ) of the actor's weights, by rounding to the nearest level.

Schemes (uniform and per layer; the step is `Δ = max|W| / q`, with the same per-layer `w_max` that the conductance
mapping of sgrl/noise.py uses, and each weight becomes `Δ · round(w / Δ)`):
  odin       (default) ODIN synapses: `bits` is the width of the MAGNITUDE (3 -> 0..7) and the sign goes separately,
             q = 2^bits - 1, i.e. 2q+1 = 15 values with 3 bits. In ODIN the sign belongs to the
             presynaptic neuron (Dale's law), not to the synapse: a neuron with mixed-sign outputs is
             duplicated into an excitatory and an inhibitory twin (see wann_snn/hw/README.md), so that
             each weight keeps its sign and only the magnitude is quantized. `quantize_actor` counts
             those twins (`dale_twins`).
  symmetric  `bits` bits WITH sign: q = 2^(bits-1) - 1 (with 2 bits it is ternary {-Δ, 0, +Δ}).

Only the actor's `NoisyLinear` synaptic layers are touched. Biases are digital (as in the noise model)
and are left in floating point unless `include_bias=True`. The critic is not deployed and is not touched.
Quantization is "fake": the weights are still stored as float32 but only take grid values,
so the same `ActorCritic` evaluates them unchanged; the integer codes come out of `w / scale`.
"""
from __future__ import annotations

import torch

from .noise import NoisyLinear


SCHEMES = ("odin", "symmetric")


def n_levels_per_side(bits: int, scheme: str = "odin") -> int:
    """Maximum level `q` of the grid {-q..q}·Δ."""
    if scheme == "odin":
        if bits < 1:
            raise ValueError(">= 1 magnitude bit is needed")
        return 2**bits - 1
    if scheme == "symmetric":
        if bits < 2:
            raise ValueError(">= 2 bits are needed (1 signed bit only leaves zero)")
        return 2 ** (bits - 1) - 1
    raise ValueError(f"scheme {scheme!r}; options: {SCHEMES}")


def quantize_tensor(w: torch.Tensor, bits: int, scheme: str = "odin") -> tuple[torch.Tensor, float]:
    """-> (weights rounded to the grid, step Δ). An all-zero tensor is returned unchanged (Δ = 0)."""
    q = n_levels_per_side(bits, scheme)
    w_max = float(w.abs().max())
    if w_max == 0.0:
        return w.clone(), 0.0
    step = w_max / q
    return torch.round(w / step).clamp(-q, q) * step, step


@torch.no_grad()
def quantize_actor(actor: torch.nn.Module, bits: int, include_bias: bool = False, scheme: str = "odin") -> dict:
    """Quantizes *in place* the `NoisyLinear` layers of `actor`. -> per-tensor info (step, w_max, squared error).

    If `actor` is a copy freshly loaded from disk the original checkpoint is not affected.
    """
    info = {}
    for name, m in actor.named_modules():
        if not isinstance(m, NoisyLinear):
            continue
        tensors = [("weight", m.weight)] + ([("bias", m.bias)] if include_bias else [])
        for pname, p in tensors:
            wq, step = quantize_tensor(p.data, bits, scheme)
            w_max = step * n_levels_per_side(bits, scheme)
            info[f"{name}.{pname}"] = {"step": step, "w_max": w_max, "numel": p.numel(),
                                       "sq_err": float((wq - p.data).pow(2).sum()),  # not normalised
                                       "n_unique": int(torch.unique(wq).numel())}
            if pname == "weight":  # columns = presynaptic neurons; mixed sign = a Dale twin is needed
                info[f"{name}.weight"]["dale_twins"] = int(((wq > 0).any(0) & (wq < 0).any(0)).sum())
            p.data.copy_(wq)
    if not info:
        raise ValueError("the actor has no NoisyLinear layers")
    return info


def weight_rmse(info: dict) -> float:
    """RMS error of the *weights* (not biases) against the nominal ones, normalised by each layer's w_max:
    the same definition as `weight_rmse` in scripts/noise_eval.py, so they can be compared on a common axis."""
    sq = n = 0.0
    for k, v in info.items():
        if k.endswith(".weight") and v["w_max"] > 0:
            sq, n = sq + v["sq_err"] / v["w_max"] ** 2, n + v["numel"]
    return (sq / n) ** 0.5
