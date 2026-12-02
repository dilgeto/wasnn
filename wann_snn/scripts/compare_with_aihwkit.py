#!/usr/bin/env python3
"""
Compares OUR memristor noise models with those of the REAL aihwkit, weight by weight and per mechanism.

  aihwkit side : ReRamCMONoiseModel (single, its default converter), the same model with SinglePairConductanceConverter
                 (pair = option B) and PCMLikeNoiseModel, using its inference API (`apply_noise`).
  Our side     : (a) sg's sgrl/noise.py (PyTorch port, already with apply_sgrl_cmo_mapping.py applied) and
                 (b) build/memnoise_stats (C++ port of memristor_noise.hpp, the one of wann_*_noise).

Since the random generators are different, samples are not compared one by one:
  * DETERMINISTIC cases (the three noise scales at 0): the read weights must coincide (|Δ| < 1e-5·max|w|);
  * RANDOM cases: mean and deviation PER WEIGHT of N samples (program one chip + read). Passes if |Δmean| < 5 standard
    errors and the ratio of deviations is within 1 ± 5.5·sqrt((kurtosis-1)/(2(N-1))) (≈ ±10 % if Gaussian, N = 3000;
    wider where the drift squeezes the devices against g_min/g_max and almost all the samples fall on one point). Each mechanism is tested separately (programming only,
    read only, drift only and the three together), several times and SG-type matrices (dense, with zeros) and WANN-type (±L).
  * occupancy (--occupancy-check): the sweeps use occupancies 6.25-100 % of g_max, an extension of ours that aihwkit does not have
    (w_max = max|w|/occ). It is checked by having aihwkit compute that same mapping with dummy weights that widen the range
    (augment_for_occupancy) and comparing only the real weights.
  * informative: aihwkit's `apply_drift_noise` (program_analog_weights -> drift_analog_weights flow) recomputes
    the minimum/maximum of the already perturbed tensor; it measures how far that path deviates from `apply_noise`.

How to get aihwkit (nothing needs compiling: the noise models are pure PyTorch):
  A) installed:        pip install aihwkit            (if there is a wheel for your Python)
  B) from source:      git clone https://github.com/IBM/aihwkit  and pass --aihwkit-src /path/to/aihwkit
     (it loads only inference/{noise,converter} without importing the compiled extensions).
It runs code from the aihwkit repo you indicate: use one that you cloned yourself.

Usage (from any directory):
  python wann_snn/scripts/compare_with_aihwkit.py --aihwkit-src ~/aihwkit [--sgrl-repo sg]
        [--memnoise-bin build/memnoise_stats] [--n 3000] [--quick] [--models reramcmo pcm] [--out results.csv]
        [--occupancy-check [--occupancies 0.0625 0.125 0.25 0.5] [--skip-base]]
Exit codes: 0 = everything matches, 1 = there are differences (they are listed), 2 = something is missing (aihwkit, SG or the binary).
It only evaluates individual weights: it simulates no networks and does not train.
"""
from wasnn_paths import REPO as WASNN_REPO, SCRIPTS, WS, EVAL, ensure_workspace, sibling_workspace  # noqa: E402,F401
ensure_workspace()  # relative paths below are relative to runs/wann_snn/
import argparse
import csv
import itertools
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

# aihwkit defaults for ReRAM-CMO (SingleDeviceConductanceConverter) and PCM (SinglePairConductanceConverter)
CMO_GMAX, CMO_GMIN, PCM_GMAX = 88.199997, 9.0, 25.0
TIMES_ALL = (1.0, 3600.0, 86400.0, 31536000.0)
MECHS = {"none": (0, 0, 0), "prog": (1, 0, 0), "read": (0, 1, 0), "drift": (0, 0, 1), "all": (1, 1, 1)}


# ----------------------------------------------------------------------------------------------------------------------
# aihwkit loading
# ----------------------------------------------------------------------------------------------------------------------
def _stub_package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [str(path)]
    m.__package__ = name
    sys.modules[name] = m


def load_aihwkit(src):
    """Returns (ReRamCMONoiseModel, PCMLikeNoiseModel, SinglePairConductanceConverter, origin)."""
    if src:
        root = Path(src).expanduser().resolve()
        pkg = root / "src" / "aihwkit" if (root / "src" / "aihwkit").is_dir() else root / "aihwkit"
        if not (pkg / "inference" / "noise" / "reram.py").is_file():
            sys.exit(f"Cannot find inference/noise/reram.py under {root} (is it a clone of IBM/aihwkit?)")
        # "Empty" packages that point to the source code: this way the __init__.py (which import the compiled
        # extensions) are not executed and only the noise modules can be imported.
        for name, path in (("aihwkit", pkg), ("aihwkit.inference", pkg / "inference"),
                           ("aihwkit.inference.noise", pkg / "inference" / "noise"),
                           ("aihwkit.inference.converter", pkg / "inference" / "converter")):
            _stub_package(name, path)
        try:
            import importlib
            importlib.import_module("aihwkit.exceptions")
        except Exception:                                   # exceptions.py imports something heavy: the class is enough
            ex = types.ModuleType("aihwkit.exceptions")
            ex.ArgumentError = type("ArgumentError", (Exception,), {})
            sys.modules["aihwkit.exceptions"] = ex
        origin = f"source code in {pkg}"
    else:
        origin = "installed"
    try:
        from aihwkit.inference.noise.reram import ReRamCMONoiseModel
        from aihwkit.inference.noise.pcm import PCMLikeNoiseModel
        from aihwkit.inference.converter.conductance import SinglePairConductanceConverter
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not import aihwkit ({e}).\n  Install it (pip install aihwkit) or pass --aihwkit-src DIR with a clone "
                 f"of https://github.com/IBM/aihwkit")
    import aihwkit
    ver = getattr(aihwkit, "__version__", "?")
    return ReRamCMONoiseModel, PCMLikeNoiseModel, SinglePairConductanceConverter, f"{origin} (version {ver})"


def load_ours(sgrl_repo):
    sgrl_repo = Path(sgrl_repo).expanduser().resolve()
    if not (sgrl_repo / "sgrl" / "noise.py").is_file():
        sys.exit(f"Cannot find {sgrl_repo}/sgrl/noise.py (--sgrl-repo)")
    sys.path.insert(0, str(sgrl_repo))
    from sgrl import noise as N
    if not hasattr(N.ReRamCMOModel, "g_offset"):
        sys.exit("sgrl/noise.py does not have the CMO mapping. Apply:\n  python wann_snn/scripts/apply_sgrl_cmo_mapping.py "
                 f"{sgrl_repo}")
    if "aihwkit: keys in PERCENT" not in (sgrl_repo / "sgrl" / "noise.py").read_text(encoding="utf-8"):
        sys.exit("sgrl/noise.py has step 1 but not step 2 (exact aihwkit replica). Run again "
                 f"apply_sgrl_cmo_mapping.py {sgrl_repo}")
    return N


# ----------------------------------------------------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------------------------------------------------
def test_weights(kind):
    import torch
    if kind == "sg":        # dense layer with weights of disparate magnitudes, zeros and small values
        g = torch.Generator().manual_seed(0)
        w = torch.cat([torch.randn(1, 44, generator=g) * 0.4, torch.tensor([[1.0, -1.0, 0.0, 0.02]])], 1)
    else:                   # WANN: all ±L
        w = torch.tensor([[5., -5., 5., 5., -5., -5., 5., -5., 5., 5., -5., 5.]])
    return w.float()


def aihwkit_model(kind, mapping, scales, classes):
    cmo, pcm, pair_conv, _ = classes
    p, r, d = scales
    if kind == "pcm":
        return pcm(g_max=PCM_GMAX, prog_noise_scale=p, read_noise_scale=r, drift_scale=d)
    m = cmo(g_max=CMO_GMAX, g_min=CMO_GMIN, prog_noise_scale=p, read_noise_scale=r, drift_scale=d)
    if mapping == "pair":
        m.g_converter = pair_conv(g_max=CMO_GMAX, g_min=CMO_GMIN)
    return m


def augment_for_occupancy(W, kind, mapping, occ):
    """aihwkit has no "occupancy" (it always maps the maximum to g_max), but it can be made to compute the
    mapping of occupancy `occ` by adding dummy weights that widen the range, and discarding their read:
      * pair / PCM : a dummy weight of magnitude max|w|/occ  -> scale = (g_max-g_min)·occ/max|w|, same as w_max = max|w|/occ.
      * single     : dummy weights at c ± R/occ (c = centre and R = radius of [min W, max W]) -> the range [c-R/occ, c+R/occ] goes to
                     [g_min, g_max], i.e. g = g_c + (w-c)·occ/(2R)·(g_max-g_min): the centred mapping we use (for
                     symmetric weights, ±max|w|/occ)."""
    import torch
    if occ >= 1.0:
        return W
    if kind == "pcm" or mapping == "pair":
        extra = [float(W.abs().max()) / occ]
    else:
        lo, hi = float(W.min()), float(W.max())
        c, R = 0.5 * (lo + hi), 0.5 * (hi - lo)
        extra = [c - R / occ, c + R / occ]
    return torch.cat([W, torch.tensor([extra], dtype=W.dtype)], 1)


def sample_aihwkit(model, W, t, n, seed, two_step=False, aug=None):
    import torch
    torch.manual_seed(seed)
    Win = W if aug is None else aug
    k = W.numel()
    out = np.empty((n, k))
    try:
        for i in range(n):
            if two_step:
                wp, nu = model.apply_programming_noise(Win.clone())
                res = model.apply_drift_noise(wp, nu, t)
            else:
                res = model.apply_noise(Win.clone(), t)
            out[i] = res.reshape(-1)[:k].double().numpy()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"aihwkit's own code failed while sampling ({type(e).__name__}: {e}).\n"
                 f"  It is usually a version incompatibility (aihwkit applies numpy.log10/sqrt to torch tensors).\n"
                 f"  torch {torch.__version__}, numpy {np.__version__}: try another version of numpy or aihwkit.")
    return out


def sample_sgrl(N, kind, mapping, scales, W, t, n, seed, occ=1.0):
    import torch
    p, r, d = scales
    if kind == "pcm":
        m = N.PCMModel(g_max=PCM_GMAX, prog_noise_scale=p, read_noise_scale=r, drift_scale=d)
    else:
        m = N.ReRamCMOModel(g_max=CMO_GMAX, g_min=CMO_GMIN, prog_noise_scale=p, read_noise_scale=r, drift_scale=d,
                            mapping=mapping)
    gen = torch.Generator().manual_seed(seed)
    wmax = float(W.abs().max()) / occ
    out = np.empty((n, W.numel()))
    for i in range(n):
        x = N.Crossbar(W, wmax, m)
        x.program(gen)
        out[i] = x.read(t, gen).reshape(-1).double().numpy()
    return out


def stats_cpp(binary, kind, mapping, scales, W, t, n, seed, occ=1.0):
    wl = ",".join(f"{v:.9g}" for v in W.reshape(-1).tolist())
    cmd = [str(binary), "--model", "pcm" if kind == "pcm" else "reramcmo", "--weights", wl, "--w-max", f"{float(W.abs().max()) / occ:.9g}",
           "--t", repr(t), "--n", str(n), "--prog", str(scales[0]), "--read", str(scales[1]), "--drift", str(scales[2]),
           "--seed", str(seed)]
    if kind != "pcm":
        cmd += ["--mapping", mapping, "--g-max", repr(CMO_GMAX), "--g-min", repr(CMO_GMIN)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        sys.exit(f"{binary} failed: {res.stderr.strip()}")
    rows = [tuple(map(float, l.split())) for l in res.stdout.strip().splitlines()[1:]]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


# ----------------------------------------------------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------------------------------------------------
def compare(mean_a, sd_a, mean_b, sd_b, n, scale, deterministic, kurt=None):
    """-> (ok, max|z|, ratio_min, ratio_max, max|Δmedia|/scale)."""
    dm = np.abs(mean_a - mean_b)
    tiny = 1e-5 * scale
    if deterministic:
        ok = bool(dm.max() < tiny and sd_a.max() < tiny and sd_b.max() < tiny)
        return ok, 0.0, 1.0, 1.0, float(dm.max() / scale)
    both_det = (sd_a < tiny) & (sd_b < tiny)
    se = np.sqrt((sd_a ** 2 + sd_b ** 2) / n)
    z = np.where(both_det, np.where(dm < tiny, 0.0, np.inf), dm / np.maximum(se, 1e-300))
    ratio = np.where(both_det, 1.0, sd_a / np.maximum(sd_b, 1e-300))
    # Standard error of the ratio of two deviations: sqrt((kurt-1)/(2n)) (= 1/sqrt(n) if Gaussian, kurt = 3). With drift at 1 year
    # the devices stuck at g_min/g_max end up against the clipping and almost all the samples fall on one point: the kurtosis is
    # huge and the deviation depends on a few tail samples, so the measured kurtosis (aihwkit's sample) is used.
    k = np.full_like(sd_a, 3.0) if kurt is None else np.maximum(kurt, 1.0)
    tol = 5.5 * np.sqrt((k - 1.0) / (2.0 * (n - 1)))
    r_ok = np.where(both_det, True, np.abs(ratio - 1.0) <= tol)
    ok = bool(np.max(np.abs(z)) < 5.0 and r_ok.all())
    return ok, float(np.max(np.abs(z))), float(ratio.min()), float(ratio.max()), float(dm.max() / scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aihwkit-src", default=None, help="clone of IBM/aihwkit (otherwise the installed aihwkit is used)")
    ap.add_argument("--sgrl-repo", default=str(WASNN_REPO / "sg"))
    ap.add_argument("--memnoise-bin", default=str(_ROOT / "build" / "memnoise_stats"))
    ap.add_argument("--n", type=int, default=3000, help="samples per case and method")
    ap.add_argument("--quick", action="store_true", help="only t = 1 s and 1 year, N/3: to check that everything loads")
    ap.add_argument("--models", nargs="+", default=["reramcmo", "pcm"], choices=["reramcmo", "pcm"])
    ap.add_argument("--no-cpp", action="store_true")
    ap.add_argument("--no-sgrl", action="store_true")
    ap.add_argument("--occupancy-check", action="store_true",
                    help="in addition (or alone, with --skip-base) tests occupancies < 1, our extension used by the sweeps: "
                         "aihwkit computes the same mapping by adding dummy weights (see augment_for_occupancy)")
    ap.add_argument("--occupancies", type=float, nargs="+", default=[0.0625, 0.125, 0.25, 0.5])
    ap.add_argument("--skip-base", action="store_true", help="skip the base grid (occupancy 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="CSV with all the cases")
    a = ap.parse_args()

    import torch  # noqa: F401  (fails early and with a clear message if it is not there)
    classes = load_aihwkit(a.aihwkit_src)
    print(f"aihwkit: {classes[3]}")
    N = None if a.no_sgrl else load_ours(a.sgrl_repo)
    binary = Path(a.memnoise_bin)
    if not a.no_cpp and not binary.is_file():
        print(f"{binary} does not exist. Build it: cmake --build build --target memnoise_stats  (or use --no-cpp)")
        sys.exit(2)
    n = max(300, a.n // 3) if a.quick else a.n
    times = (1.0, 31536000.0) if a.quick else TIMES_ALL

    cases = []
    for kind in a.models:
        for mapping in (("single", "pair") if kind == "reramcmo" else ("pair",)):
            if not a.skip_base:
                for wk, mech, t in itertools.product(("sg", "wann"), MECHS, times):
                    cases.append((kind, mapping, wk, mech, t, 1.0))
            if a.occupancy_check:
                for occ, wk, mech, t in itertools.product(a.occupancies, ("sg", "wann"), ("none", "prog", "all"), (1.0, 31536000.0)):
                    cases.append((kind, mapping, wk, mech, t, occ))
    if not cases:
        sys.exit("No cases: --skip-base without --occupancy-check")
    print(f"{len(cases)} cases, {n} samples per case and method\n")
    print(f"{'caso':52s} {'vs':6s} {'ok':3s} {'max|z|':>7s} {'sd min..max':>13s} {'max|Δ|/max|w|':>14s}")

    rows, bad = [], []
    for ci, (kind, mapping, wk, mech, t, occ) in enumerate(cases):
        W = test_weights(wk)
        scales = MECHS[mech]
        det = mech == "none"
        model = aihwkit_model(kind, mapping, scales, classes)
        ref = sample_aihwkit(model, W, t, n, a.seed + ci, aug=augment_for_occupancy(W, kind, mapping, occ))
        m_a, s_a = ref.mean(0), ref.std(0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            kurt = np.where(s_a > 1e-12, ((ref - m_a) ** 4).mean(0) / np.maximum(ref.var(0), 1e-300) ** 2, 3.0)
        scale = float(W.abs().max())
        label = f"{kind}/{mapping}/{wk}/{mech}/t={t:g}" + (f"/occ={occ:g}" if occ < 1 else "")
        results = []
        if N is not None:
            o = sample_sgrl(N, kind, mapping, scales, W, t, n, a.seed + 1000 + ci, occ)
            results.append(("SG", m_a, s_a, o.mean(0), o.std(0, ddof=1)))
        if not a.no_cpp:
            cm, cs = stats_cpp(binary, kind, mapping, scales, W, t, n, a.seed + 2000 + ci, occ)
            results.append(("C++", m_a, s_a, cm, cs))
        for who, ma, sa, mb, sb in results:
            ok, zmax, r0, r1, dmax = compare(mb, sb, ma, sa, n, scale, det, kurt)  # (ours) vs (aihwkit)
            print(f"{label:52s} {who:6s} {'ok' if ok else 'NO':3s} {zmax:7.2f} {r0:6.3f}..{r1:5.3f} {dmax:14.2e}")
            rows.append(dict(case=label, vs=who, ok=ok, max_z=zmax, sd_ratio_min=r0, sd_ratio_max=r1, max_dmean_rel=dmax))
            if not ok:
                bad.append((label, who))

    # informative: aihwkit's two-step path (program_analog_weights -> drift_analog_weights) versus apply_noise
    print("\nInformative: aihwkit in two steps (apply_programming_noise + apply_drift_noise) versus apply_noise "
          "(both are aihwkit; it measures the effect of the second step renormalising min/max)")
    for kind, mapping, wk in (("reramcmo", "single", "sg"), ("reramcmo", "pair", "sg"), ("pcm", "pair", "sg")):
        if kind not in a.models:
            continue
        W, sc = test_weights(wk), MECHS["all"]
        for t in (1.0, 31536000.0):
            m1 = aihwkit_model(kind, mapping, sc, classes)
            r1_ = sample_aihwkit(m1, W, t, n, a.seed + 5000)
            r2_ = sample_aihwkit(aihwkit_model(kind, mapping, sc, classes), W, t, n, a.seed + 6000, two_step=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                k1 = np.where(r1_.std(0) > 1e-12, ((r1_ - r1_.mean(0)) ** 4).mean(0) / np.maximum(r1_.var(0), 1e-300) ** 2, 3.0)
            ok, zmax, q0, q1, dmax = compare(r2_.mean(0), r2_.std(0, ddof=1), r1_.mean(0), r1_.std(0, ddof=1), n,
                                             float(W.abs().max()), False, k1)
            print(f"  {kind}/{mapping}/{wk}/all/t={t:g}: max|z|={zmax:.2f}  sd {q0:.3f}..{q1:.3f}  max|Δmedia|/max|w|={dmax:.2e}")

    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV: {a.out}")
    print(f"\n{len(rows) - len(bad)}/{len(rows)} comparisons coincide with aihwkit.")
    if bad:
        print("DIFFERENCES in:")
        for label, who in bad:
            print(f"  {label} ({who})")
        sys.exit(1)


if __name__ == "__main__":
    main()
