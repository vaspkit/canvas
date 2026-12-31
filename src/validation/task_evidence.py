"""Task-level checks on explicitly paired calculations, independent of local probes."""

import numpy as np

from canvas.io.json_files import digest_file, read_json

from .suite import _case

# Arrays use identical row order, signed frequencies, and engineering Voigt strain.
# A 2D stiffness is per in-plane length. Never infer it from a vacuum volume.
TASKS = {
    "eos": {"volume": "A^3", "bulk_modulus": "GPa", "bulk_derivative": "1"},
    "elasticity": {"soec": ("GPa", "N/m")},
    "toec": {"toec": ("GPa", "N/m")},
    "phonon": {"frequency": "THz", "group_velocity": "m/s"},
    "qha": {"thermal_expansion": "1/K", "cp": "J/mol/K", "cv": "J/mol/K"},
    "md": {"rdf": "1", "msd": "A^2"},
    "diffusion": {"diffusivity": "m^2/s"},
    "neb": {"barriers": "eV"},
    "ssneb": {"enthalpy_barriers": "eV"},
    "thermal": {"heat_current": "eV A/ps", "conductivity": "W/m/K"},
    "structure_search": {"relative_energies": "eV/atom"},
    "defect": {"formation_energy": "eV"},
    "gsfe": {"fault_energy": "mJ/m^2"},
    "tensile": {"strength": ("GPa", "N/m"), "failure_strain": "1"},
    "relax": {"residual_force": "eV/A"},
}


def model_card(model):
    """Pin weights and selected head or the actual analytic pair parameters."""
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

    if type(model) is LennardJonesPotential:
        return dict(
            kind="lj", epsilon=model.epsilon, sigma=model.sigma, cutoff=model.cutoff
        )
    from canvas.potentials.mlip.mace import MACEPotential

    if type(model) is not MACEPotential:
        raise ValueError("Paired assessment suites require native MACE or LJ")
    artifact = model._checkpoint_model_file()
    if artifact["sha256"] != digest_file(model.model_path):
        raise ValueError("Changed model file")
    return dict(
        kind="mace",
        sha256=artifact["sha256"],
        head=model._calculator.head,
        dtype=model.dtype,
        options=model.calculator_kwargs,
    )


def evaluate_tasks(cell, model, context):
    """Require matched host, units, sampling axes and a converged solver receipt.

    The caller supplies paired measurements in the suite format. No new trajectory
    is implied by an archive comparison. Only named observables count as evidence.
    """
    path = context["suite"]
    archive = read_json(path)
    host = archive["host"]
    if (
        list(cell.elements) != host["elements"]
        or list(cell.pbc) != host["pbc"]
        or any(
            np.shape(host[k]) != np.shape(a)
            or not np.allclose(host[k], a, rtol=0, atol=1e-8)
            for k, a in (
                ("lattice", cell.lattice),
                ("positions", cell.cartesian_coords),
            )
        )
        or archive["models"] != {"candidate": model_card(model)}
    ):
        raise ValueError("Assessment evidence belongs to another structure or model")
    tasks = TASKS if context["name"] == "all" else [context["name"]]
    required = {(t, k) for t in tasks for k in TASKS[t]}
    rows = []
    seen = set()
    for c in archive["cases"]:
        task, key = c["task"], c["property"]
        if task not in TASKS:
            raise ValueError("Unknown evidence task")
        if task not in tasks:
            continue
        if (task, key) not in required or c["id"] in seen:
            raise ValueError("Unknown task observable or repeated case")
        seen.add(c["id"])
        unit = TASKS[task][key]
        if isinstance(unit, tuple):
            unit = unit[0] if sum(cell.pbc) == 3 else unit[1]
        if (
            c["unit"] != unit
            or set(c["elements"]) != set(cell.elements)
            or c["dimension"] != f"{sum(cell.pbc)}D"
            or set(c["predictions"]) != {"candidate"}
        ):
            raise ValueError("Incompatible task evidence")
        row = _case(c, archive["models"])["rows"][0]
        row.update(id=c["id"], task=task, property=key, unit=unit, source=c["source"])
        rows.append(row)
        if row["status"] in {"unavailable", "comparison_only"}:
            context["missing"].append(c["id"] + " validation")
            continue
        pred = c["predictions"]["candidate"]
        x = np.asarray(pred["values"], float)
        ref = np.asarray(c["reference"], float)
        if pred.get("converged") is not True:
            if row["status"] == "passed":
                row["status"] = "unconverged"
            context["missing"].append(c["id"] + " solver convergence")
            continue
        if x.size > 1 and (
            not isinstance(c.get("axis"), list)
            or len(c["axis"]) != len(x)
            or c["axis"] != pred.get("axis")
        ):
            raise ValueError("Require identical reference and calculated sampling axes")
        n = {2: 3, 3: 6}.get(sum(cell.pbc))
        if key in ("volume", "bulk_modulus") and np.any(x <= 0):
            row["status"] = "unstable"
        if key in ("soec", "toec"):
            if not n or x.shape != (n,) * (2 if key == "soec" else 3):
                raise ValueError("Expected complete in-plane or 3D Voigt tensor")
            if key == "soec":
                if any(not np.allclose(a, a.T, atol=1e-8, rtol=0) for a in (x, ref)):
                    raise ValueError("SOEC matrix must be symmetric")
                row["minimum_eigenvalue"] = float(np.linalg.eigvalsh(x)[0])
                if row["minimum_eigenvalue"] <= 0:
                    row["status"] = "unstable"
        if key in ("barriers", "enthalpy_barriers") and x.shape != (2,):
            raise ValueError("Supply forward and reverse barriers")
        if key in ("barriers", "enthalpy_barriers"):
            if pred.get("saddle_verified") is not True:
                context["missing"].append(c["id"] + " saddle verification")
            if np.any(x < 0):
                row["status"] = "negative_barrier"
        if key == "frequency":
            row["imaginary_modes"] = int(np.sum(x < -c.get("atol", 0)))
            row["minimum_thz"] = float(x.min())
            if np.any((x < -c.get("atol", 0)) != (ref < -c.get("atol", 0))):
                row["status"] = "imaginary_mismatch"
        if key == "relative_energies":
            if x.ndim != 1 or x.size < 2:
                raise ValueError("Supply at least two ordered candidates")
            row["ground_state"] = int(x.argmin())
            if ref[x.argmin()] - ref.min() > c.get("atol", 0):
                row["status"] = "ordering_mismatch"
        required.discard((task, key))
    context["missing"].extend(f"{t}.{k}" for t, k in sorted(required))
    return dict(
        sha256=digest_file(path),
        rows=rows,
        scope="paired archive",
        failures=[
            r["id"]
            for r in rows
            if r["status"] not in ("passed", "comparison_only", "unavailable")
        ],
    )
