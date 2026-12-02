#!/usr/bin/env python3
"""Adds `--reramcmo-mapping legacy|pair|single` to sg/sgrl/noise.py (the SG side of
`wann_snn/scripts/run_paper_noise_cmo_mapping.sh`). Instead of a diff (which
`git apply` rejects if the file differs a little) it edits by text anchors.

  python wann_snn/scripts/apply_sgrl_cmo_mapping.py [path/to/surrogate-gradient-rl] [--check] [--revert-info]

* Works with or without the occupancy option already present (the anchors do not touch its lines).
* Idempotent and step by step: step 0 = occupancy (--occupancy: effective w_max = w_max / occupancy);
  step 1 = pair/single mapping; step 2 = exact replica of aihwkit in pair/single (acceptance window
  of the programming noise and no clipping of g_prog). It applies only what is missing, so it also works if you already ran the
  previous version of the script (step 1 only).
* All or nothing: if an anchor is missing or repeated it writes nothing and says which one.
* --check only reports the state (writes nothing).
Does not change the default behaviour (mapping = "legacy").
"""
import argparse
import sys
from pathlib import Path

EDITS = [
    # (name, unique anchor, replacement)
    ("ReRamCMOModel.mapping",
     """    n_levels: int = 0

    def program(self, g_t, gen):
        coeff = self.prog_coeff.get(""",
     """    n_levels: int = 0
    # Weight -> conductance mapping (same meaning as CmoMapping in memristor_noise.hpp / --reramcmo-mapping):
    #   legacy  differential pair, inactive branch at 0 and read clipped to >= g_min per branch (historical: even with zero noise it zeroes
    #           the weights with g < g_min and shrinks the rest)
    #   pair    differential pair with g_min on both branches: the floor cancels (like aihwkit's SinglePairConductanceConverter)
    #   single  one device per weight, affine (matrix min -> g_min, max -> g_max; SingleDeviceConductanceConverter,
    #           the one of ReRamCMONoiseModel in aihwkit). The occupancy (max|w|/w_max) centres and clips the range used.
    mapping: str = "legacy"

    @property
    def g_offset(self) -> float:  # resting conductance of each branch of the pair (only mapping == "pair")
        return self.g_min if self.mapping == "pair" else 0.0

    def program(self, g_t, gen):
        coeff = self.prog_coeff.get("""),
    ("NoiseConfig.reramcmo_mapping",
     """    reramcmo_g_min: float = 1.0

    def scales(self):""",
     """    reramcmo_g_min: float = 1.0
    reramcmo_mapping: str = "legacy"  # legacy | pair | single (see ReRamCMOModel)

    def scales(self):"""),
    ("build_model",
     """read_noise_scale=r, drift_scale=d, n_levels=cfg.n_levels)
        if not (0.0 <= m.g_min < m.g_max):""",
     """read_noise_scale=r, drift_scale=d, n_levels=cfg.n_levels,
                          mapping=cfg.reramcmo_mapping)
        if cfg.reramcmo_mapping not in ("legacy", "pair", "single"):
            raise ValueError("reramcmo_mapping must be legacy, pair or single")
        if not (0.0 <= m.g_min < m.g_max):"""),
    ("add_noise_args",
     """    g.add_argument(f"--{prefix}reramcmo-g-min", type=float, default=d.reramcmo_g_min)
""",
     """    g.add_argument(f"--{prefix}reramcmo-g-min", type=float, default=d.reramcmo_g_min)
    g.add_argument(f"--{prefix}reramcmo-mapping", choices=("legacy", "pair", "single"), default=d.reramcmo_mapping,
                   help="ReRAM-CMO weight->conductance: legacy (hist., the g_min floor distorts the weights), pair (differential pair "
                        "with g_min on both branches) or single (one affine device, like aihwkit)")
"""),
    ("Crossbar.__init__",
     """        g = (weight.abs() / self.w_max).clamp(0.0, 1.0) * model.g_max
        zero = torch.zeros_like(g)
        self.g_pos, self.g_neg = torch.where(weight > 0, g, zero), torch.where(weight < 0, g, zero)
        self.state = None""",
     """        self.single = getattr(model, "mapping", "legacy") == "single"
        if self.single:
            # one device per weight: affine in [min(W), max(W)] of the matrix (aihwkit does it per tile)
            lo, hi, amax = float(weight.min()), float(weight.max()), float(weight.abs().max())
            if not hi - lo > 1e-12:  # a single value: aihwkit would divide by 0; symmetric range +-|w|
                m = amax if amax > 0 else 1.0
                lo, hi = -m, m
            occ = min(1.0, max(0.0, amax / self.w_max)) if amax > 0 else 1.0
            total = model.g_max - model.g_min
            self.w_lo, self.g_lo, self.sc = lo, model.g_min + 0.5 * (1.0 - occ) * total, occ * total / (hi - lo)
            self.g_pos, self.g_neg = self.g_lo + (weight - lo) * self.sc, None
        else:
            # offset = g_min in "pair" (inactive branch at g_min, useful range g_max - g_min); in "legacy" 0 and g_max
            self.offset = float(getattr(model, "g_offset", 0.0))
            self.span = model.g_max - self.offset
            g = (weight.abs() / self.w_max).clamp(0.0, 1.0) * self.span
            zero = torch.zeros_like(g)
            self.g_pos = torch.where(weight > 0, g, zero) + self.offset
            self.g_neg = torch.where(weight < 0, g, zero) + self.offset
        self.state = None"""),
    ("Crossbar.program",
     """        self.state = (self.model.program(self.g_pos, gen), self.model.program(self.g_neg, gen))""",
     """        self.state = (self.model.program(self.g_pos, gen),
                      None if self.g_neg is None else self.model.program(self.g_neg, gen))"""),
    ("Crossbar.read",
     """        gp, gn = (self.model.read(s, t, gen) for s in self.state)
        return (gp - gn) * (self.w_max / self.model.g_max)""",
     """        if self.single:
            return self.w_lo + (self.model.read(self.state[0], t, gen) - self.g_lo) / self.sc
        gp, gn = (self.model.read(s, t, gen) for s in self.state)
        return (gp - gn) * (self.w_max / self.span)"""),
]

# Step 0: occupancy (equivalent to the old occupancy patch, but by anchors: it only applies BEFORE the mapping and fails if the
# mapping is already in place). Adds NoiseConfig.occupancy and --occupancy: effective w_max = w_max / occupancy.
EDITS_OCC = [
    ("NoiseConfig.occupancy",
     """    w_max: Optional[float] = None  # |w| that maps to g_max; None = max|W| of each layer
""",
     """    w_max: Optional[float] = None  # |w| that maps to g_max; None = max|W| of each layer
    occupancy: float = 1.0  # fraction of g_max at which each layer's largest |w| ends up (effective w_max = w_max / occupancy)
"""),
    ("add_noise_args --occupancy",
     """    g.add_argument(f"--{prefix}w-max", type=float, default=None, help="default: max|W| of each layer")
""",
     """    g.add_argument(f"--{prefix}w-max", type=float, default=None, help="default: max|W| of each layer")
    g.add_argument(f"--{prefix}occupancy", type=float, default=d.occupancy,
                   help="fraction of g_max at which each layer's largest |w| ends up (1 = whole range, default)")
"""),
    ("NoisyLinear.program",
     """        w_max = cfg.w_max if cfg.w_max else float(w.abs().max().clamp_min(1e-8))""",
     """        w_max = (cfg.w_max if cfg.w_max else float(w.abs().max().clamp_min(1e-8))) / cfg.occupancy"""),
]

# Step 2 (exact replica of aihwkit with the pair/single mappings; "legacy" stays bit by bit as before). The lines it touches
# exist the same with or without step 1, so it is applied on either of the two states.
EDITS_V2 = [
    ("ReRamCMOModel.program: acceptance window",
     """        coeff = self.prog_coeff.get(self.acceptance_range, self.prog_coeff[min(self.prog_coeff)])
""",
     """        if self.mapping == "legacy":
            coeff = self.prog_coeff.get(self.acceptance_range, self.prog_coeff[min(self.prog_coeff)])
        else:  # aihwkit: keys in PERCENT (0.2, 2); the default 2e-2 is not a key -> falls to min() = the 0.2 % window
            coeff = next((c for k, c in self.prog_coeff.items() if abs(k * 100.0 - self.acceptance_range) < 1e-9),
                         self.prog_coeff[min(self.prog_coeff)])
"""),
    ("ReRamCMOModel.program: clipping of g_prog",
     """        g = (g_t + self.prog_noise_scale * sig * _randn(g_t, gen)).clamp(0.0, self.g_max)
        return {"g": _quantize(g, self.g_max, self.n_levels)}""",
     """        g = g_t + self.prog_noise_scale * sig * _randn(g_t, gen)
        if self.mapping == "legacy" or self.n_levels > 1:  # aihwkit does not clip g_prog (only the read, to [g_min, g_max])
            g = g.clamp(0.0, self.g_max)
        return {"g": _quantize(g, self.g_max, self.n_levels)}"""),
]
V2_MARK = "aihwkit: keys in PERCENT"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", default=str(Path(__file__).resolve().parents[2] / "sg"))
    ap.add_argument("--check", action="store_true", help="only report the state")
    a = ap.parse_args()
    path = Path(a.repo) / "sgrl" / "noise.py"
    if not path.is_file():
        sys.exit(f"{path} does not exist")
    s = path.read_text(encoding="utf-8")
    print(f"{path}")
    occ_marks = ["occupancy: float" in s, "--{prefix}occupancy" in s, "/ cfg.occupancy" in s]
    v0 = all(occ_marks)
    if any(occ_marks) and not v0:
        sys.exit("  occupancy applied HALFWAY (there are remains but not everything). Restore the file (git checkout sgrl/noise.py) "
                 "and run again.")
    v1 = "reramcmo_mapping" in s and "g_offset" in s and "self.single" in s
    v2 = V2_MARK in s
    if not v1 and ("reramcmo_mapping" in s or "self.single" in s):
        sys.exit("  CMO mapping: applied HALFWAY (there are remains but not everything). Restore the file (git checkout sgrl/noise.py) "
                 "and run again.")
    if v2 and not v1:
        sys.exit("  step 2 present without step 1: restore the file (git checkout sgrl/noise.py) and run again.")
    todo = ([] if v0 else EDITS_OCC) + ([] if v1 else EDITS) + ([] if v2 else EDITS_V2)
    print(f"  step 0 (occupancy): {'already applied' if v0 else 'pending'};  "
          f"step 1 (pair/single mapping): {'already applied' if v1 else 'pending'};  "
          f"step 2 (exact aihwkit replica in pair/single): {'already applied' if v2 else 'pending'}")
    if not todo:
        print("  nothing to do")
        return
    bad = [(n, s.count(anchor)) for n, anchor, _ in todo if s.count(anchor) != 1]
    if bad:
        for n, c in bad:
            print(f"  anchor '{n}': {c} matches (1 expected)")
        sys.exit("  Nothing was written: this noise.py differs from the expected version. Give me `git log -1 --oneline` and "
                 "`git diff --stat` de ese repo.")
    print("  all the anchors were found")
    if a.check:
        return
    for _, anchor, new in todo:
        s = s.replace(anchor, new)
    path.write_text(s, encoding="utf-8")
    print(f"  applied ({len(todo)} edits). Review with: git -C {a.repo} diff --stat")


if __name__ == "__main__":
    main()
