"""Sample equilibrium integrands and umbrella coordinates with BAOAB."""

from pathlib import Path

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.core.execution import _ordered_histories, current_execution
from canvas.free_energy.engine import estimate
from canvas.free_energy.window_cache import read_window, seal_window
from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
)
from canvas.md.bias import harmonic_bias
from canvas.md.nvt import LangevinNVT


class _Window:
    """Fixed-cell force adapter. No pressure observable is defined here."""

    def __init__(self, potential, p, state, sites):
        self.potential = potential
        self.p = p
        self.state = state
        self.sites = sites

    def compute(self, structure):
        energy, forces, _ = self.potential.compute(structure, compute_stress=False)
        if self.p["method"] == "umbrella":
            self.observable, bias, extra = harmonic_bias(
                structure, self.p["cv_atoms"], *self.state
            )
            self.bias = bias
            self.extra = extra
            return energy + bias, forces + extra, None
        k = self.p["spring_ev_a2"]
        displacement = structure.cartesian_coords - self.sites
        reference = 0.5 * k * np.sum(displacement**2)
        self.observable = float(energy - reference)
        mixed = self.state * forces - (1 - self.state) * k * displacement
        mixed[0] = 0
        return reference + self.state * self.observable, mixed, None


def _sample_one(potential, item):
    """Use the seed of the window index, independent of scheduling order.

    Save only completed windows. Interrupted windows regenerate their own
    deterministic stream. A cache mismatch fails before any MD steps.
    """
    structure, p, state, seed, index = item
    job = structure, potential, p, state, seed, index
    pinned = p["method"] == "ti"
    path = None
    if p.get("window_cache"):
        path = Path(f"{p['output_prefix']}_windows")/f"{index:04d}.json"
        config = dict(p, index=index, state=state)
        for name in ("window_workers", "window_grid", "windows", "lambda_grid"):
            config.pop(name, None)
        identity = calculation_identity([structure], potential, config, "free_energy")
        if path.exists():
            saved = load_checkpoint(path)
            if not saved:
                raise ValueError("Unreadable window checkpoint")
            saved = read_window(job, saved, identity)
            if len(saved["samples"]) != p["sampling_steps"]:
                raise ValueError("Incomplete window")
            return saved
    adapter = _Window(potential, p, state, structure.cartesian_coords.copy())
    md = LangevinNVT(
        structure.copy(), adapter, p["timestep_fs"], p["temperature_k"],
        p["friction_per_fs"], fix_com=False, seed=seed,
    )
    kt = BOLTZMANN_CONSTANT_EV_K * p["temperature_k"]
    md.velocities = md.rng.normal(size=md.positions.shape)*np.sqrt(kt/md.masses)
    result = dict(samples=[])
    if pinned:
        md.velocities[0] = 0
        md.noise_sigma[0] = 0
        result["mass"] = float(md.masses[0, 0])
        result["mass_amu"] = float(md.masses_amu[0])
    else:
        result.update(bias_ev=[], bias_forces_ev_a=[])
    md.run(p["equilibration_steps"])
    for _ in md.irun(p["sampling_steps"]):
        result["samples"].append(float(adapter.observable))
        if not pinned:
            result["bias_ev"].append(float(adapter.bias))
            # Save only CV atoms, in cv_atoms order, in Cartesian eV/Å.
            ids = np.asarray(p["cv_atoms"])-1
            result["bias_forces_ev_a"].append(adapter.extra[ids].tolist())
    if path is not None:
        result["calculation_identity"] = identity
        seal_window(job, result)
        atomic_dump_json(result, path)
    return result


def sample_windows(structure, potential, p):
    """Sample independent fixed-cell states without mutating the caller's input."""
    p = p.copy()
    p.pop("bias_factor", None)
    pinned = p["method"] == "ti"
    n = structure.num_atoms
    if pinned and (
        not all(structure.pbc) or n < 2 or len(set(structure.elements)) != 1
    ):
        raise ValueError("Pinned TI requires a periodic monatomic solid with N >= 2.")
    states = p["lambda_grid"] if pinned else p["windows"]
    seeds = np.random.SeedSequence(p["sampling_seed"]).spawn(len(states))
    # Each job owns the entire BAOAB history for one window. Only the seed,
    # physical state and grid index affect sampling, never the process ID.
    resources = current_execution(p)
    workers = p.get("window_workers", 1)
    if resources["num_workers"] == 1:
        resources["num_workers"] = workers
    elif workers not in (1, resources["num_workers"]):
        raise ValueError("window_workers conflicts with num_workers")
    if resources["inference_batch"] != 1:
        raise ValueError("Sequential BAOAB steps require inference_batch=1")
    for key in resources:
        p.pop(key, None)
    resources["num_workers"] = min(len(states), resources["num_workers"])
    jobs = ((structure, p, state, seeds[i], i) for i, state in enumerate(states))
    steps = len(states) * (p["equilibration_steps"] + p["sampling_steps"])
    runs = _ordered_histories(potential, _sample_one, jobs, resources,
                              structure, steps)
    series = [run["samples"] for run in runs]
    if pinned:
        freq = 1e3*np.sqrt(p["spring_ev_a2"]/runs[0]["mass"])/(2*np.pi)
        result = estimate(
            dict(
                p,
                estimator="frenkel_ladd",
                derivatives_ev=series,
                reference_thz=[float(freq)] * (3 * (n - 1)),
                site_count=n,
                anchor_mass_amu=runs[0]["mass_amu"],
                volume_a3=structure.volume,
            )
        )
        result.update(derivatives_ev=series, reference_frequency_thz=freq)
    else:
        windows = [
            dict(center=c, stiffness=k, samples=x) for (c, k), x in zip(states, series)
        ]
        result = estimate(dict(p, estimator="umbrella", windows=windows))
        result.update(windows=windows, cv_atoms=p["cv_atoms"],
                      bias_ev=[r["bias_ev"] for r in runs],
                      bias_forces_ev_a=[r["bias_forces_ev_a"] for r in runs])
    for key in (
        "sampling_seed",
        "equilibration_steps",
        "sampling_steps",
        "timestep_fs",
        "friction_per_fs",
    ):
        result[key] = p[key]
    return result
