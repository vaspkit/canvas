"""Exchange active and converged LJ bands at a fully evaluated boundary."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from canvas.free_energy.window_cache import transfer_hash, unpack_record
from canvas.io.checkpoint import _calculation_identity, sanitize_for_json
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

from .path import NEBEndpointLoader
from .schema import DEFAULT_NEB_PARAMS

_PRE_TRANSFER_ENGINE = "a969e5dad44618b0e45b9c167e81ca36f01623f5413d9143f0381f771fc6eec2"


def local_identity(saved, identity, structures, potential, settings, task):
    """Permit earlier local writers with the same scientific state."""
    if "payload" in saved or saved.get("calculation_identity") == identity:
        return identity
    previous = _calculation_identity(
        structures, potential, settings, task,
        legacy_engine="51e1cb0b9fe176a4108a82826cc5f662abb4434507d838ff30641ac38aa42e7b",
    )
    if saved.get("calculation_identity") == previous:
        return previous
    # The first portable writer sealed running records and path receipts only.
    # Matching the old engine alone is insufficient: recompute every input,
    # including its backend implementation, then verify the seal if present.
    portable = "6e3a60964ddf4c9b644121f29af1227362b2f3e6facbe2aea313303e2a946363"
    legacy = portable if "transfer_sha256" in saved else _PRE_TRANSFER_ENGINE
    return _calculation_identity(
        structures, potential, settings, task, legacy_engine=legacy,
    )


def band_contract(engine, original):
    """Bind scientific controls and either file or in-memory endpoints."""
    p, lj = engine.params, engine.potential
    if type(lj) is not LennardJonesPotential or not hasattr(original, "elements"):
        return None
    names = (p.get("input_structure"), p.get("final_structure"))
    if hasattr(names[1], "cartesian_coords"):
        return pair_contract(original, names[1], lj, p)
    if not all(isinstance(x, (str, Path)) and Path(x).is_file() for x in names):
        return None
    # A caller can also supply an in-memory structure along with a filename.
    # Never authorize handoff if that label describes a different structure.
    loaded = NEBEndpointLoader._to_structure(names[0], "IS")
    if (list(loaded.elements) != list(original.elements)
            or any(not np.array_equal(getattr(loaded, k), getattr(original, k))
                   for k in ("frac_coords", "lattice", "selective_mask"))):
        return None
    endpoints = [sha256(Path(x).read_bytes()).hexdigest() for x in names]
    return _contract(original, endpoints, lj, p)


def pair_contract(start, end, lj, params):
    """Preserve both unwrapped coordinates and all per-component mobility."""
    if type(lj) is not LennardJonesPotential:
        return None
    frames = [
        dict(cartesian_A=s.cartesian_coords, elements=list(s.elements),
             selective_mask=s.selective_mask, lattice_A=s.lattice, pbc=list(s.pbc))
        for s in (start, end)
    ]
    return _contract(start, frames, lj, params)


def _contract(original, endpoints, lj, p):
    if p["auto_relax"] or p["atom_mapping"] != "input" or p["cell_mapping"] != "input":
        return None
    local = {"output_prefix", "output_report", "output_plot", "print_interval",
             "resume_calc", "checkpoint_file", "final_structure", "auto_plot"}
    controls = {k: p[k] for k in DEFAULT_NEB_PARAMS if k in p and k not in local}
    if "risk_action" in controls:
        controls["risk_action"] = "pause"
    if controls.get("derivative_method") == "finite_difference":
        controls.pop("derivative_method")
    controls["variable_cell"] = bool(p.get("variable_cell", False))
    if not controls["variable_cell"]:
        from .schema import CELL_DEFAULTS

        for key in CELL_DEFAULTS:
            if key != "variable_cell":
                controls.pop(key, None)
    model = dict(backend="lennard_jones", epsilon_ev=lj.epsilon,
                 sigma_angstrom=lj.sigma, cutoff_angstrom=lj.cutoff,
                 energy_shifted=True)
    if lj.dtype != "float64":
        model["dtype"] = lj.dtype
    return sanitize_for_json({
        "schema": "canvas.band-1", "controls": controls, "potential": model,
        "endpoints": endpoints,
        "species": list(original.elements), "pbc": list(original.pbc),
    })


def observe(engine, active):
    """Count interior evaluations, excluding cache reconstruction on replay."""
    if getattr(engine, "_transfer_contract", None) is None:
        return
    if engine._transfer_rebuild:
        engine._transfer_rebuild = False
        return
    counts = engine._transfer_counts
    counts["evaluations"] += len(active)
    counts["held"] += engine.n_images - len(active)
    mask = np.zeros(engine.n_images, bool)
    mask[active] = True
    counts["active"] = [True, *mask.tolist(), True]


def seal_band(engine, record):
    """Seal the actual optimizer boundary, including a final convergence audit."""
    spec = engine._transfer_contract
    if spec is not None and "active" in engine._transfer_counts:
        record["force_counts"] = engine._transfer_counts.copy()
        record["transfer_sha256"] = transfer_hash(spec, sanitize_for_json(record))


def restore_band(engine, saved, identity_params):
    """Validate the sender's envelope before any evaluator is invoked."""
    ident = local_identity(
        saved, engine._run_identity, [engine.initial_structure, engine.final_structure],
        engine.potential, identity_params, type(engine).__name__,
    )
    record = unpack_record(saved, engine._transfer_contract, ident)
    if "payload" not in saved:
        if "force_counts" in record:
            engine._transfer_counts = record["force_counts"]
            engine._transfer_rebuild = engine.cell is not None
        else:
            # Local legacy files have no accurate held-image history.
            engine._transfer_contract = None
        return record
    data = record["data"]
    engine._transfer_terminal = record["complete"]
    if engine._transfer_terminal:
        # An old completed report omits the optimization chart. Never infer
        # it from a rounded trajectory, particularly in a variable cell.
        terminal = saved.get("transfer_terminal")
        if (not isinstance(terminal, dict) or not data["converged"]
                or data["iterations"] != terminal["iteration"]):
            raise ValueError("Missing or invalid converged band state")
        data = terminal
    path = np.asarray(data["coordinates"], float)
    n = len(engine.initial_structure)
    splits = data["insertions"]
    count = engine.n_images + len(splits)
    step = data["iteration"]
    if (path.shape != (count + 2, 3 * (n + 2 * int(engine.cell is not None)))
            or not 1 <= step <= engine.max_iters
            or len(data["active"]) != count + 2
            or (splits and not engine.params["auto_neb"])
            or (data["stationary_indices"] and not engine.params["multi_ci"])):
        raise ValueError("Invalid live NEB image set")
    engine._transfer_counts = {k: data[k] for k in ("evaluations", "held", "active")}
    chart = path.reshape(count + 2, -1, 3)
    images = []
    optimizer = data["optimizer"]
    if optimizer["optimizer_type"] != engine.params["optimizer_type"]:
        raise ValueError("Incompatible NEB optimizer")
    if optimizer["optimizer_type"] == "fire2":
        # ProjectedOptimizer exposes L-BFGS-only fields even in FIRE2 mode.
        if "pairs" in optimizer or "previous" in optimizer:
            raise ValueError("Unexpected secant memory on native FIRE2")
        optimizer = dict(optimizer, previous=None, pairs=[])
    state = dict(optimizer_state=optimizer)
    if engine.cell is not None:
        # SSNEB checkpoints precede the optimizer update. Rebuild all force
        # and stress caches once, as on a local SSNEB continuation.
        for i, target in ((0, engine.cell.start), (-1, engine.cell.end)):
            if not np.allclose(chart[i], target, atol=1e-12, rtol=1e-12):
                raise ValueError("Incompatible SSNEB endpoint")
            chart[i] = target
        images = [engine.cell.image(engine.initial_structure, q) for q in chart]
        state.update(band_coordinates=chart.tolist(), energies=[0.] * len(images),
                     true_forces=np.zeros((len(images), n, 3)).tolist())
        engine._transfer_rebuild = True
    else:
        # Native snapshots precede update k. Fixed-cell Python records the
        # number k-1 of updates already made. Reevaluate the physical images.
        if not engine._transfer_terminal:
            step -= 1
        for i, target in ((0, engine.initial_structure), (-1, engine.final_structure)):
            if not np.allclose(chart[i], target.cartesian_coords, atol=1e-12, rtol=1e-12):
                raise ValueError("Incompatible NEB endpoint")
        for x in chart:
            image = engine.initial_structure.copy()
            image.cartesian_coords = x
            images.append(image)
        values = [engine._evaluate_structure(s) for s in images]
        state.update(cartesian_coordinates=chart.tolist(), energies=[e for e, _ in values],
                     true_forces=[f.tolist() for _, f in values])
    return dict(task_type="neb", completed_step=step, insertions=splits,
                stationary_indices=data["stationary_indices"], engine_state=state,
                path_structures=[sanitize_for_json(s) for s in images])
