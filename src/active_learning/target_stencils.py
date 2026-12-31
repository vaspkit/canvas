"""Prepare ordered training geometries and reduce their *external* labels."""

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure, structure_from_frame
from canvas.io.extxyz import read_frames
from canvas.train.material_targets import _stencil, _VOIGT
from canvas.train.objectives import UNITS


_FIELDS = {
    "eos": {"volume_ratios"},
    "elastic": {"step"},
    "phonon": {"step", "qpoints", "supercell", "displacement_symmetry"},
    "defect": {"path", "vacancies", "chemical_potentials"},
    "migration": {"path", "intermediates"},
    "gsfe": {"mobile", "shifts"},
    "tensile": {"direction", "strains"},
    "phase": {"path"},
    "surface": {"path"},
    "thermal": {"path"},
}
_FIT = {"eos", "elastic", "phonon", "defect", "migration"}


def _indices(values, size):
    if (
        not isinstance(values, list)
        or not values
        or any(type(i) is not int or not 0 <= i < size for i in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Specify distinct zero-based site indices")
    return values


def _array(values, ndim):
    a = np.asarray(values)
    if (
        a.dtype.kind not in "fiu"
        or a.ndim != ndim
        or not a.size
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite nonempty geometry parameters")
    return a.astype(float)


def _additional(cell, kind, cfg):
    if "path" in cfg:
        if "vacancies" in cfg:
            raise ValueError("Specify either path or vacancies for defects")
        states = [structure_from_frame(f) for f in read_frames(cfg["path"])]
        if not states:
            raise ValueError("Empty target structure file")
        if kind == "migration":
            from canvas.neb.interpolator import NEBInterpolator
            from canvas.validation.propagation import _check_cell

            ids = cell.site_properties.get("id")
            if ids is not None and np.unique(ids).size != len(cell):
                raise ValueError("Duplicate migration atom IDs")
            for s in states:
                _check_cell(cell, s)
                if not np.array_equal(ids, s.site_properties.get("id")):
                    raise ValueError("Migration image IDs must match the host")
            if "intermediates" in cfg:
                count = cfg["intermediates"]
                if len(states) != 1 or type(count) is not int or count < 1:
                    raise ValueError("Supply one endpoint and a positive image count")
                mask = cell.selective_mask & states[0].selective_mask
                if not np.all(mask):
                    raise ValueError("Provide explicit images for constrained paths")
                states = (
                    NEBInterpolator.linear_interpolate(cell, states[0], count) + states
                )
        return states
    if kind == "defect":
        if len(cell) < 2:
            raise ValueError("Cannot remove the only site")
        return [
            Structure._from_native(
                cell.lattice,
                elements=np.delete(cell.elements, i).tolist(),
                frac_coords=np.delete(cell.frac_coords, i, axis=0),
                pbc=cell.pbc,
            )
            for i in _indices(cfg.get("vacancies"), len(cell))
        ]
    if kind == "gsfe":
        mobile = _indices(cfg.get("mobile"), len(cell))
        shifts = _array(cfg.get("shifts"), 2)
        if (
            len(mobile) == len(cell)
            or shifts.shape[1] != 3
            or np.any(shifts[:, ~np.asarray(cell.pbc)])
        ):
            raise ValueError("Use a proper subset and fractional periodic shifts")
        states = []
        for shift in shifts:
            s = cell.copy()
            frac = s.frac_coords.copy()
            frac[mobile] += shift
            s.frac_coords = frac
            states.append(s)
        return states
    if kind == "tensile":
        unit = _array(cfg.get("direction"), 1)
        strain = _array(cfg.get("strains"), 1)
        if unit.size != 3 or not np.linalg.norm(unit) or np.min(strain) <= -1:
            raise ValueError("Need a nonzero direction and engineering strain > -1")
        unit /= np.linalg.norm(unit)
        # Impose F = I + strain * u u^T along a Cartesian unit vector u.
        rows = cell.lattice[np.asarray(cell.pbc)]
        if not np.allclose(
            unit @ np.linalg.pinv(rows) @ rows, unit, atol=1e-10, rtol=0
        ):
            raise ValueError("Tensile direction must lie in the periodic subspace")
        states = []
        for value in strain:
            sample = cell.copy()
            sample.lattice = cell.lattice @ (np.eye(3) + value * np.outer(unit, unit))
            sample.frac_coords = cell.frac_coords.copy()
            states.append(sample)
        return states
    raise ValueError(f"{kind} requires path to ordered additional ExtXYZ frames")


def _reduce_pairs(cell, row):
    """Use the actual supercell group only for explicitly symmetric labels."""
    from canvas.phonon.displacement_symmetry import DisplacementSymmetry

    matrix = np.asarray(row["supercell"])
    if matrix.ndim == 1:
        matrix = np.diag(matrix)
    sc, _, translations = StructureBuilder.make_supercell(cell, matrix)
    home = np.flatnonzero(np.all(translations == 0, axis=1))
    plan = DisplacementSymmetry(sc, home, 1e-7)
    states = []
    for atom, slot in plan.tasks:
        for sign in (-1, 1):
            s = sc.copy()
            xyz = sc.cartesian_coords.copy()
            xyz[home[atom]] += sign * row["step"] * plan.directions[atom, slot]
            s.cartesian_coords = xyz
            states.append(s)
    return states, plan


def prepare(cell, properties, add):
    """Return frame groups and training stencils referring to the same indices."""
    groups, jobs = {}, []
    if not isinstance(properties, dict) or not properties:
        raise ValueError("Provide a nonempty properties mapping")
    for kind, cfg in properties.items():
        if kind not in _FIELDS or not isinstance(cfg, dict):
            raise ValueError(f"Unsupported target group {kind}")
        curve = kind in ("phase", "surface", "gsfe", "tensile")
        allowed = set(_FIELDS[kind])
        if curve:
            allowed.add("fit")
            if type(cfg.get("fit", False)) is not bool:
                raise ValueError("fit must be boolean")
        if kind == "gsfe" and cfg.get("fit"):
            allowed.add("plane")
        if kind in _FIT or cfg.get("fit"):
            allowed.update({"scale", "weight"})
        if set(cfg) - allowed:
            raise ValueError(f"Unknown {kind} target option")
        group = groups[kind] = [0]
        if "path" in _FIELDS[kind] or kind in ("gsfe", "tensile"):
            group.extend(add(s) for s in _additional(cell, kind, cfg))
        if kind not in _FIT and not cfg.get("fit"):
            continue
        label = {k: cfg.get(k, 1.0) for k in ("scale", "weight")}
        if any(
            type(v) not in (float, int) or not np.isfinite(v) or v <= 0
            for v in label.values()
        ):
            raise ValueError("Training scales and weights must be finite and positive")
        row = dict(property=kind, label=label, frame=0)
        symmetric = cfg.get("displacement_symmetry", False)
        if type(symmetric) is not bool:
            raise ValueError("displacement_symmetry must be boolean")
        if kind == "eos":
            row.update(volume_ratios=cfg.get("volume_ratios"))
        elif kind == "elastic":
            row.update(property="elastic_tensor" if all(cell.pbc) else "elastic_reduced",
                       step=cfg.get("step", 0.001))
        elif kind == "phonon":
            row.update(
                step=cfg.get("step", 0.01),
                supercell=cfg.get("supercell"),
                qpoints=cfg.get("qpoints", [[0, 0, 0]]),
            )
        elif kind == "defect":
            row.update(chemical_potentials=cfg.get("chemical_potentials", {}))
        elif kind == "migration" or curve:
            row.update(images=group[1:])
            if kind == "gsfe":
                plane = cfg.get("plane", np.flatnonzero(cell.pbc)[:2].tolist())
                if not isinstance(plane, list) or any(
                    np.asarray(cfg["shifts"])[:, i].any() for i in range(3) if i not in plane
                ):
                    raise ValueError("Slip must lie in the selected plane")
                row["plane"] = plane
            if kind == "tensile":
                row["direction"] = cfg["direction"]
        frames = [(s,) for s in add.frames]
        for index in group[1:] if kind == "defect" else [None]:
            spec = dict(row, label=label.copy())
            if index is not None:
                spec["defect_frame"] = index
            # The exact differentiable training stencil fixes all atom, image,
            # strain and q conventions. Only positions are read at this point.
            states, key, _, stencil = _stencil(spec, frames)
            plan = None
            if symmetric:
                states, plan = _reduce_pairs(cell, spec)
            indices = [add(s) for s in states]
            if kind in ("eos", "elastic", "phonon"):
                if len(set(indices)) != len(states):
                    raise ValueError("Stencil is unresolved at geometry precision")
                groups[kind] = indices
            spec["label"]["unit"] = UNITS[key]
            jobs.append((spec, indices, stencil, plan))
    return groups, jobs


def _spectrum(forces, stencil, plan):
    """Return sorted signed eigenvalues (THz²) on commensurate q points."""
    h, sites, phases, masses = stencil
    n = len(masses)
    # F(-h)-F(+h) gives +2h times the Hessian in eV/Å².
    slopes = (forces[::2] - forces[1::2]) / (2 * h)
    if plan is not None:
        raw = np.zeros((n, 3, len(sites), 3))
        for key, values in zip(plan.tasks, slopes):
            raw[key] = values
        slopes = plan.reconstruct(raw).reshape(3 * n, len(sites), 3)
    roots = np.repeat(np.sqrt(masses), 3)
    weights = EV_AMU_ANG2_TO_THZ**2 / np.outer(roots, roots)
    result = []
    for phase in phases:
        folded = np.zeros((n, 3 * n, 3), complex)
        np.add.at(folded, sites, slopes.transpose(1, 0, 2) * phase[:, None, None])
        dyn = folded.transpose(1, 0, 2).reshape(3 * n, 3 * n) * weights
        result.append(np.linalg.eigvalsh((dyn + dyn.conj().T) / 2))
    return np.array(result)


def reduce_labels(job, labels):
    """Derive a training record with no predictions or holdout labels."""
    row, indices, info, plan = job
    refs = [labels[i] for i in indices]
    energy = np.array([r.energy for r in refs])
    kind = row["property"]
    if kind in ("phase", "surface", "gsfe", "tensile", "elastic_reduced"):
        from canvas.train.curve_targets import contract

        stress = None
        if kind.startswith(("elastic", "tensile")):
            stress = np.array([r.stress for r in refs])
        target = contract(kind, info, [r.structure for r in refs], energy, stress)
    elif kind == "eos":
        target = (energy - energy[info]) / len(refs[0].structure)
    elif kind == "elastic_tensor":
        # d(tensile Cauchy stress)/d(engineering strain), in GPa.
        stress = np.array([r.stress for r in refs])
        diff = (stress[1::2] - stress[::2]) / (2 * info)
        tangent = np.stack([diff[:, i, j] for i, j in _VOIGT])
        target = (tangent + tangent.T) * (0.5 * EV_PER_ANGSTROM_CUBED_TO_GPA)
    elif kind == "phonon":
        target = _spectrum(np.array([r.forces for r in refs]), info, plan)
    elif kind == "defect":
        target = energy[1] - info[0] * energy[0] - info[1]
    elif kind == "migration":
        if np.count_nonzero(energy == energy.max()) != 1:
            raise ValueError("Unresolved reference migration maximum")
        target = energy.max() - energy[[0, -1]]
    else:
        raise ValueError(f"Unknown target {kind}")
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite target")
    row["label"]["target"] = target.tolist()
    return row
