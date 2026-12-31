"""Ordered sampling of fixed-cell points and independent loading histories."""

from itertools import tee
from pathlib import Path

from canvas.core.execution import (
    current_execution,
    energy_evaluator,
    ordered_potential_map,
    property_evaluator,
    validate_execution_support,
)
from canvas.relax.optimizer import StructureOptimizer


def sample_resources(params, potential, task):
    """Check the resolved branch before evaluating even the reference cell."""
    controls = dict(params, **current_execution(params))
    controls["compute_device"] = getattr(
        potential, "device", controls.get("compute_device", "cpu")
    )
    if (controls["num_workers"] > 1 or controls["inference_batch"] > 1
            or controls["parallel_backend"] == "mpi"):
        # Native callers can supply an initialized backend without specifying
        # potential_type. Do not serialize a DFT journal or restart state.
        from canvas.potentials.dft.gpw import GPWPotential
        from canvas.potentials.dft.vasp import VASPPotential

        if isinstance(potential, VASPPotential):
            controls["potential_type"] = "vasp"
        elif isinstance(potential, GPWPotential):
            controls["potential_type"] = "gpw"
    resources = validate_execution_support(controls, task)
    if resources["inference_batch"] > 1 and not callable(
        getattr(potential, "compute_batch", None)
    ):
        raise ValueError(f"Batched {task} requires potential.compute_batch")
    return resources


def _relax_point(potential, job):
    """Optimize one point, returning its total energy and Cauchy stress."""
    label, structure, gradient, options = job
    optimizer = StructureOptimizer(structure, potential, options)
    relaxed = optimizer.run()
    if optimizer.result is None or not optimizer.result.converged:
        if label.startswith("EOS"):
            raise RuntimeError(
                f"{label} did not converge; its energy has not been accepted. "
                "Increase max_iters or inspect the structure."
            )
        raise RuntimeError(
            f"Elastic sample ionic relaxation did not converge ({label})"
        )
    energy, _, stress = potential.compute(relaxed)
    return float(energy), stress, relaxed, gradient


def fixed_cell_samples(engine, points, *, elastic):
    """Yield E (eV), stress (eV/Å³), final cell and optional 3×3 gradient.

    Each item in points is (sample ID, strained cell, deformation gradient).
    All points originate at the *same* reference state. The coordinator owns
    the fitting and checkpoint order. Each local optimization is sequential.
    """
    model = engine.potential
    resources = engine._resources
    if engine.relax_atoms and (not elastic or engine.primitive.num_atoms > 1):
        options = dict(
            relax_mode="positions", force_tol=engine.fmax,
            grad_tol=1e-6 if elastic else engine.grad_tol,
            max_iters=int(engine.params["max_iters"]), print_interval=0,
            nprint=0, verbose=False, traj_interval=0, output_structure=False,
        )
        jobs = ((key, cell, gradient, options) for key, cell, gradient in points)
        yield from ordered_potential_map(model, _relax_point, jobs, resources)
        return

    # tee buffers at most the outstanding batches, not the full strain grid.
    metadata, stream = tee(points)
    cells = (cell for _, cell, _ in stream)
    evaluator = (property_evaluator(model, resources, compute_stress=True)
                 if elastic else energy_evaluator(model, resources))
    with evaluator as evaluate:
        for result, (_, cell, gradient) in zip(evaluate(cells), metadata):
            if elastic:
                energy, _, stress = result
            else:
                energy, stress = result, None
            yield float(energy), stress, cell, gradient


def strain_grid(engine, reference, patterns, cached, deform, *, prefix="mode"):
    """Build uncached deformations lazily in mode-major order."""
    for index, pattern in patterns:
        for i, delta in enumerate(engine.strains):
            key = f"{prefix}_{index}_pt_{i}"
            if key not in cached:
                state = deform(reference, delta * pattern)
                if isinstance(state, tuple):
                    yield (key, *state)
                else:
                    yield key, state, None


def _run_case(potential, job):
    """Each independent branch owns only its numbered output directory."""
    engine, structure, controls = job
    return engine(structure, potential, controls).run()


def run_independent(engine, cases, potential, directory, params):
    """Run isolated serial histories and return results in submission order.

    Branches never share an optimizer state. Numbering rather than naming by
    species or orientation also isolates duplicate cases in the same series.
    """
    resources = current_execution(params)
    if resources["inference_batch"] != 1:
        raise ValueError("Independent optimization histories require inference_batch=1")
    if resources["num_workers"] > 1:
        from canvas.potentials.dft.gpw import GPWPotential
        from canvas.potentials.dft.vasp import VASPPotential

        if isinstance(potential, (GPWPotential, VASPPotential)):
            raise ValueError("Independent histories cannot share electronic state")
        if str(getattr(potential, "device", "cpu")) != "cpu":
            raise ValueError("Parallel optimization histories require CPU inference")
    root = Path(directory).expanduser().resolve()

    def jobs():
        for index, (structure, controls) in enumerate(cases, 1):
            folder = root / f"case_{index:04d}"
            resume = controls.get("resume_calc", False)
            if folder.is_symlink():
                raise ValueError(f"Refusing linked case directory: {folder}")
            settings = dict(controls, num_workers=1, parallel_backend="serial")
            if not settings.get("output_prefix"):
                raise ValueError("run_many requires a nonempty output_prefix")
            for name in ("output_prefix", "output_structure", "output_trajectory",
                         "output_report", "output_plot", "output_logfile",
                         "checkpoint_file"):
                value = settings.get(name)
                if not value:
                    continue
                if name in ("output_trajectory", "output_structure") and (
                    str(value).lower() in ("off", "none", "false", "no")
                ):
                    continue
                if Path(value).name != str(value) or str(value) in (".", ".."):
                    raise ValueError(f"run_many requires a file name for {name}")
                settings[name] = str(folder / value)
            folder.mkdir(parents=True, exist_ok=resume)
            yield engine, structure, settings

    return list(ordered_potential_map(potential, _run_case, jobs(), resources))
