"""Conservative, read-only label and split audit for small training archives."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.active_learning.labeling import read_reference
from canvas.active_learning.targets import _archives
from canvas.crystor.fingerprint import nearest_displacement, same_structure
from canvas.io.json_files import digest_file

from .registry import _digest


def _align(first, second, tol):
    """Find a verified atom map for rigidly rotated row cells, r2 = r1 @ Q.

    A general supercell or alternative basis can establish leakage without
    determining a unique transfer of tensor labels. Flag those for review.
    """
    if sorted(first.elements) != sorted(second.elements) or not np.array_equal(
        first.pbc, second.pbc
    ):
        return
    q = np.linalg.solve(first.lattice, second.lattice)
    if not np.allclose(q.T @ q, np.eye(3), atol=1e-9, rtol=0):
        return
    x, y = first.frac_coords, second.frac_coords
    for anchor in np.flatnonzero(np.array(second.elements) == first.elements[0]):
        offsets = y - (y[anchor] - x[0])
        cost = np.array([
            [np.linalg.norm(nearest_displacement(v - u, second.lattice, second.pbc))
             if first.elements[i] == second.elements[j] else np.inf
             for j, v in enumerate(offsets)]
            for i, u in enumerate(x)
        ])
        rows, order = linear_sum_assignment(cost)
        if cost[rows, order].max() <= tol:
            yield q, order, float(cost[rows, order].max())


def _compare(a, b, tol, periodic=False):
    """Compare only commensurate labels in eV/atom, eV/Å and eV/Å³."""
    if periodic:
        from .curation import periodic_maps

        if len(a.structure) > len(b.structure):
            a, b = b, a
        maps = periodic_maps(a.structure, b.structure, tol["distance_a"])
    else:
        maps = ((slice(None), *r) for r in _align(
            a.structure, b.structure, tol["distance_a"]
        ))
    if (a.stress is None) != (b.stress is None):
        return "missing_stress", {}
    if a.polarization is not None or b.polarization is not None:
        return "polarization_requires_review", {}
    errors = []
    for ids, q, order, distance in maps:
        values = dict(
            distance_a=distance,
            energy_ev_atom=abs(a.energy / len(a.structure) - b.energy / len(b.structure)),
            force_ev_a=np.linalg.norm(a.forces[ids] @ q - b.forces[order], axis=1).max(),
        )
        if a.stress is not None:
            values["stress_ev_a3"] = np.max(abs(q.T @ a.stress @ q - b.stress))
        if periodic and distance <= 1e-8 and all(
            value <= tol[key] for key,value in values.items()
        ):
            return "duplicate", values
        errors.append(values)
    if not errors:
        return "unresolved_mapping", {}
    best = min(errors, key=lambda v: max(x / tol[k] for k, x in v.items()))
    if any(v > tol[k] for k, v in best.items()):
        return "label_conflict", best
    return ("duplicate" if best["distance_a"] <= 1e-8 else "near_duplicate"), best


def run_audit(cell, potential, settings, folder):
    """Propose indices only. Never delete data or silently merge conflicting labels."""
    tol = dict(distance_a=1e-4, energy_ev_atom=1e-6, force_ev_a=1e-5,
               stress_ev_a3=1e-7)
    if settings.keys() - {"archives", "holdouts", "parent", "tolerances", "max_force", "version", "curate", "publish"}:
        raise ValueError("Unexpected data audit option")
    if "curate" in settings and "version" not in settings:
        raise ValueError("Curation requires version metadata")
    overrides = settings.get("tolerances", {})
    if not isinstance(overrides, dict) or overrides.keys() - tol.keys():
        raise ValueError("Unknown audit tolerance")
    tol.update(overrides)
    limit = settings.get("max_force")
    if any(type(x) not in (int, float) or not np.isfinite(x) or x <= 0
           for x in [*tol.values(), settings.get("max_force", 1)]):
        raise ValueError("Require positive finite audit limits")
    specs = settings.get("archives")
    if not isinstance(specs, list) or not specs:
        raise ValueError("Provide checked label archives")
    # Reuse receipt, convergence and units checks. Keep even duplicate
    # frames available to the subsequent pairwise label comparison.
    protocol, _, sources = _archives(specs, SimpleNamespace(keys={}))
    refs = [r for spec in specs for r in read_reference(spec["labels"])]
    holdouts = settings.get("holdouts", [])
    if not isinstance(holdouts, list):
        raise ValueError("Use a list of held-out ExtXYZ files")
    from canvas.active_learning.labeling import structure_from_frame
    from canvas.io.extxyz import read_frames

    protected = []
    for path in holdouts:
        rows = [structure_from_frame(row) for row in read_frames(path)]
        if not rows:
            raise ValueError("Empty holdout")
        protected.extend(rows)
    issues, keep = [], []
    for i, ref in enumerate(refs):
        force = float(np.linalg.norm(ref.forces, axis=1).max())
        if limit and force > limit:
            issues.append(dict(kind="force_outlier", frame=i, force_ev_a=force))
        for j, target in enumerate(protected):
            if same_structure(ref.structure, target, tol["distance_a"], 1e-9):
                issues.append(dict(kind="split_leakage", frame=i, holdout=j))
        redundant = False
        for j in range(i):
            prev = refs[j]
            if same_structure(prev.structure, ref.structure, tol["distance_a"], 1e-9):
                kind, errors = _compare(prev, ref, tol, "curate" in settings)
                issues.append(dict(kind=kind, frame=i, previous=j, errors=errors))
                redundant |= kind == "duplicate" and j in keep
        if not redundant:
            keep.append(i)
    identity = dict(sources=sources, parent=settings.get("parent"),
                    holdouts=[digest_file(path) for path in holdouts])
    flags = Counter(row["kind"] for row in issues)
    blocked = bool(set(flags) - {"duplicate", "near_duplicate"})
    report = dict(status="review" if blocked else "checked", dataset_id=_digest(identity),
                identity=identity, protocol=protocol, frames=len(refs), flags=dict(flags),
                sites=dict(Counter(e for r in refs for e in r.structure.elements)),
                issues=issues, tolerances=tol, keep_indices=None if blocked else keep)
    if "version" in settings:
        from .dataset_version import review_version

        report["version"] = review_version(refs, report, settings["version"], folder)
        if report["version"]["status"] == "review":
            report.update(status="review", keep_indices=None)
    if "curate" in settings:
        from .curation import curate

        report["curated"] = curate(refs, report, folder, settings["curate"])
    if "publish" in settings:
        from .handoff import publish
        if "curated" not in report:
            raise ValueError("Publishing requires curate and version")
        report["publication"]=publish(folder,report,settings["publish"])
    return report
