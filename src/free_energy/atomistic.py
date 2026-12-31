"""Fixed-cell, force-driven collective and multistate sampling."""

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.free_energy.adaptive import DistanceABF, Hills
from canvas.free_energy.engine import estimate
from canvas.free_energy.surface import axes_for, umbrella_grid
from canvas.md.collective import evaluate_cvs, restraint
from canvas.md.nvt import LangevinNVT


class _Biased:
    """Apply a fixed or adaptive generalized force to the physical backend."""

    def __init__(self, potential, p, periodic):
        self.potential = potential
        self.p = p
        self.periodic = periodic
        self.history = None
        self.step = 0
        self.state = 0

    def compute(self, structure):
        energy, forces, _ = self.potential.compute(structure, compute_stress=False)
        specs = self.p["collective_variables"]
        x, jac = evaluate_cvs(structure, specs) if specs else (None, None)
        self.x = x
        method = self.p["method"]
        if method in ("fep", "bar", "mbar"):
            self.cross = []
            for i, scale in enumerate(self.p["state_scales"]):
                bias, extra = (
                    restraint(x, jac, self.p["windows"][i], self.periodic)
                    if specs
                    else (0.0, 0.0)
                )
                self.cross.append(float(scale * energy + bias))
                if i == self.state:
                    total = scale * forces + extra
            return self.cross[self.state], total, None
        if method in ("bias", "umbrella"):
            self.bias, self.extra = restraint(
                x, jac, self.p["windows"][self.state], self.periodic
            )
            return energy + self.bias, forces + self.extra, None
        if self.history is None:
            return energy, forces, None
        self.step += 1
        if method == "abf":
            self.projected, force = self.history.update(x[0], jac[0], forces)
            self.generalized = [float(force)]
            return energy, forces + force * jac[0], None
        self.bias, general = self.history.update(x, self.step)
        self.generalized = general.tolist()
        return energy + self.bias, forces + np.einsum("i,ijk->jk", general, jac), None


def _states(p, samples):
    counts = list(map(len, samples))
    matrix = np.concatenate(samples).T
    method = p["method"]
    args = dict(p, estimator=method)
    # The atomistic hill factor is unrelated to these equilibrium estimators.
    args.pop("bias_factor", None)
    if method == "mbar":
        args.update(energies_ev=matrix.tolist(), sample_counts=counts)
    else:
        args["forward_ev"] = (samples[0][:, 1] - samples[0][:, 0]).tolist()
        if method == "bar":
            args["reverse_ev"] = (samples[1][:, 0] - samples[1][:, 1]).tolist()
    data = estimate(args)
    data.update(
        energies_ev=matrix.tolist(),
        sample_counts=counts,
        state_scales=p["state_scales"],
        windows=p["windows"],
    )
    return data


def enhanced(structure, potential, p):
    """Sample independent NVT windows or one adaptive production trajectory."""
    method = p["method"]
    specs = p["collective_variables"]
    periodic = [spec["kind"] == "dihedral" for spec in specs]
    kt = BOLTZMANN_CONSTANT_EV_K * p["temperature_k"]
    model = _Biased(potential, p, periodic)
    if method == "bias":
        energy, forces, _ = model.compute(structure.copy())
        return dict(
            cv=model.x.tolist(),
            bias_ev=model.bias,
            bias_forces_ev_a=model.extra.tolist(),
            total_energy_ev=energy,
            total_forces_ev_a=forces.tolist(),
            collective_variables=specs,
        )
    journal = None
    if p.get("checkpoint_file"):
        from canvas.free_energy.metadynamics_checkpoint import _Journal

        journal = _Journal(structure, potential, p)
        if journal.result is not None:
            return journal.result
    multistate = method in ("fep", "bar", "mbar")
    if multistate:
        count = 1 if method == "fep" else len(p["state_scales"])
    else:
        axes = axes_for(p["bin_edges"], periodic)
        count = len(p["windows"]) if method == "umbrella" else 1
    samples = []
    forces = []
    bias = []
    for i, seed in enumerate(np.random.SeedSequence(p["sampling_seed"]).spawn(count)):
        model.state = i
        md = LangevinNVT(
            structure.copy(),
            model,
            p["timestep_fs"],
            p["temperature_k"],
            p["friction_per_fs"],
            fix_com=False,
            seed=seed,
        )
        md.velocities = md.rng.normal(size=md.positions.shape) * np.sqrt(kt / md.masses)
        restoring = journal is not None and journal.state is not None
        if not restoring:
            md.run(p["equilibration_steps"])
        if method == "abf":
            model.history = DistanceABF(axes[0], kt, p["full_samples"])
        elif method in ("metadynamics", "well_tempered"):
            model.history = Hills(p, periodic, kt)
        series = []
        if restoring:
            series, forces, bias = journal.restore(md, model)
        for _ in md.irun(p["sampling_steps"] - len(series)):
            series.append(model.cross if multistate else model.x)
            if model.history is not None:
                forces.append(model.generalized)
                bias.append(model.projected if method == "abf" else model.bias)
                if journal is not None and model.step % model.history.interval == 0:
                    journal.save(md, model, series, forces, bias)
        samples.append(np.asarray(series))
    if multistate:
        out = _states(p, samples)
    elif method == "umbrella":
        out = umbrella_grid(p["windows"], samples, axes, periodic, kt)
        out.update(windows=p["windows"], cv_samples=[s.tolist() for s in samples])
    else:
        if method == "abf":
            out = model.history.finish()
            out["projected_force_ev_a"] = bias
        else:
            out = model.history.finish(axes)
            out["bias_ev"] = bias
        out.update(cv_samples=samples[0].tolist(), generalized_forces=forces)
    for key in (
        "sampling_seed",
        "sampling_steps",
        "equilibration_steps",
        "temperature_k",
        "timestep_fs",
        "friction_per_fs",
        "collective_variables",
    ):
        out[key] = p[key]
    if journal is not None:
        journal.write(out, complete=True)
    return out
