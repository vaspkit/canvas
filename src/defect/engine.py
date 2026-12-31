"""Fixed-cell energetics for neutral point defects."""

from pathlib import Path

import numpy as np

from canvas.core.structure import write_extxyz
from canvas.defect.binding import binding_energy, isolated_structures
from canvas.defect.elastic import elastic_dipole, formation_volume, relaxation_volume
from canvas.defect.formation import composition_change, formation_energy, formation_terms
from canvas.defect.generator import DefectGenerator
from canvas.defect.result import DefectResult
from canvas.defect.thermodynamics import dilute_fraction
from canvas.io.plot_config import load_plot_config
from canvas.io.plot_runtime import plot_config_context
from canvas.relax.optimizer import StructureOptimizer


def _fixed_cell_optimizer(struct, potential, p):
    """Build the same fixed-cell optimizer for defects and segregation."""
    return StructureOptimizer(
        struct,
        potential,
        relax_mode="positions",
        relax_atoms=True,
        relax_cell=False,
        optimizer_type="lbfgs",
        force_tol=p["force_tol"],
        grad_tol=1e-9,
        max_iters=p["max_iters"],
        verbose=False,
        print_interval=0,
        output_structure=False,
        traj_interval=0,
    )


def evaluate_fixed_cell(struct, potential, p):
    """Evaluate a neutral configuration using the shared fixed-cell protocol."""
    if p["relax_atoms"]:
        optimizer = _fixed_cell_optimizer(struct, potential, p)
        struct = optimizer.run()
        if not optimizer.result or not optimizer.result.converged:
            raise RuntimeError("Fixed-cell defect relaxation did not converge")
    energy, forces, stress = potential.compute(struct)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError("Nonfinite potential output")
    return struct, float(energy), stress


class DefectEngine:
    """Use one potential and one lattice for all reference and defect energies."""

    def __init__(self, struct, potential, params=None, **kwargs):
        self.generator = DefectGenerator(struct, {**(params or {}), **kwargs})
        self.params = self.generator.params
        self.potential = potential

    def evaluate(self, struct):
        """Reject unconverged or nonfinite calculations before subtraction."""
        return evaluate_fixed_cell(struct, self.potential, self.params)

    def run(self) -> DefectResult:
        """Enumerate distinct sites and write one directory per representative."""
        p, gen = self.params, self.generator
        kind, prefix = p["defect_type"], p["output_prefix"]
        config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
        stiffness = None
        if p["stiffness_file"]:
            stiffness = np.loadtxt(p["stiffness_file"], ndmin=2)
            if stiffness.shape not in ((6, 6), (12, 6)) or gen.host.pbc_dimension != 3:
                raise ValueError("Provide a 3D bulk SOEC matrix in GPa")
            stiffness = stiffness[:6]
        root = Path(f"{prefix}_defects")
        root.mkdir(parents=True, exist_ok=True)
        host, bulk, stress = self.evaluate(gen.host)
        gen.host = host
        gen._operations = None
        write_extxyz(root / "perfect.extxyz", [host], [bulk])
        mu = p["chemical_potentials"].copy()
        if len(set(host.elements)) == 1:
            mu.setdefault(host.elements[0], bulk / host.num_atoms)
        rows = []
        for index, candidate in enumerate(gen.generate(), 1):
            delta = composition_change(host, candidate.structure)
            if not (kind == "schottky" and not mu):
                missing = set(delta) - mu.keys()
                if missing:
                    raise ValueError(
                        f"Missing chemical_potentials for {sorted(missing)}"
                    )
            directory = root / f"{index:04d}"
            directory.mkdir(exist_ok=True)
            write_extxyz(directory / "initial.extxyz", [candidate.structure])
            fixed = None
            if p["relax_atoms"]:
                _, fixed, _ = evaluate_fixed_cell(candidate.structure.copy(), self.potential,
                                                  dict(p, relax_atoms=False))
            target, energy, sigma = self.evaluate(candidate.structure)
            write_extxyz(directory / "final.extxyz", [target], [energy])
            if kind == "schottky" and not mu:
                formation = energy - (host.num_atoms - 2) * bulk / host.num_atoms
            else:
                formation = formation_energy(bulk, energy, delta, mu)
            row = dict(
                type=kind,
                sites=[i + 1 for i in candidate.sites],
                origins=[None if i is None else i + 1 for i in candidate.origins],
                multiplicity=candidate.multiplicity,
                distance_angstrom=candidate.distance,
                insertion=candidate.insertion,
                delta_atoms=delta,
                energy_ev=energy,
                formation_ev=formation,
                formation_terms=formation_terms(
                    bulk, energy if fixed is None else fixed, energy, delta,
                    mu or {k: bulk / host.num_atoms for k in delta},
                    reference=("perfect.extxyz and bulk formula-unit exchange"
                               if kind == "schottky" and not mu
                               else "perfect.extxyz and chemical_potentials"),
                    direct_ev=formation,
                ),
            )
            if kind in ("cluster", "divacancy", "frenkel", "schottky"):
                isolated = []
                for j, single in enumerate(isolated_structures(host, candidate), 1):
                    ref, value, _ = self.evaluate(single)
                    isolated.append(value)
                    write_extxyz(directory / f"isolated_{j}.extxyz", [ref], [value])
                row.update(
                    isolated_ev=isolated,
                    binding_ev=binding_energy(bulk, energy, isolated),
                )
            if kind == "migration":
                from canvas.defect.migration import vacancy_hop

                with plot_config_context(config):
                    row.update(vacancy_hop(self, candidate, target, directory))
                if p["attempt_frequency_thz"]:
                    from canvas.defect.kinetics import hop_rates

                    row["kinetics"] = hop_rates(
                        row, p["temperature_k"], p["attempt_frequency_thz"]
                    )
            if host.pbc_dimension == 3 and stress is not None and sigma is not None:
                dipole = elastic_dipole(host.volume, stress, sigma)
                row["dipole_ev"] = dipole.tolist()
                row["stress_difference_ev_a3"] = (np.asarray(sigma) - stress).tolist()
            if stiffness is not None:
                if stress is None or sigma is None:
                    raise ValueError(
                        "Volume response requires stress from the potential"
                    )
                volume = relaxation_volume(dipole, stiffness)
                row["relaxation_volume_a3"] = volume
                if not delta:
                    row["formation_volume_a3"] = volume
                elif len(set(host.elements)) == 1 and set(delta) <= set(host.elements):
                    row["formation_volume_a3"] = formation_volume(
                        volume, delta, {host.elements[0]: host.volume / host.num_atoms}
                    )
            if "binding_ev" in row:
                row["interaction_ev"] = -row["binding_ev"]
            if p["temperature_k"] > 0 and kind != "migration":
                row["temperature_k"] = p["temperature_k"]
                fraction = (
                    dilute_fraction(formation, p["temperature_k"])
                    if formation > 0
                    else None
                )
                row["dilute_fraction"] = fraction
                row["below_one_percent"] = fraction is not None and fraction < 0.01
                if fraction is not None:
                    row["expected_count"] = fraction * candidate.multiplicity
            rows.append(row)
        if not rows:
            raise ValueError("No defect candidates. Check element and site selection.")
        for rank, row in enumerate(sorted(rows, key=lambda r: r["formation_ev"]), 1):
            row["rank"] = rank
        result = DefectResult(
            bulk,
            mu,
            (gen.primitive_indices + 1).tolist(),
            gen.translations.tolist(),
            rows,
        )
        if p["attempt_frequency_thz"] and not p["defect_sites"]:
            from canvas.defect.kinetics import connectivity
            from canvas.workflow.artifacts import atomic_write

            atomic_write(f"{prefix}_network.json", connectivity(gen, rows))
            if p["kmc_steps"]:
                from canvas.defect.kinetics import vacancy_walk

                paths = vacancy_walk(gen, rows, p["kmc_steps"], p["kmc_seed"])
                for index, path in enumerate(paths, 1):
                    np.savetxt(
                        f"{prefix}_kmc_{index}.dat", path,
                        header=f"time_s site dx_A dy_A dz_A seed={p['kmc_seed']}",
                    )
        result.save(prefix)
        if config["auto_plot"]:
            from canvas.defect.plotter import DefectPlotter

            DefectPlotter(result, plot_config=config).plot(prefix)
        return result
