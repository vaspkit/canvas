"""Mixed-mode grip motion and instrumented indentation postprocessing."""
import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.surface.stress import J_M2
from .relaxation import _minimize, _plane


def mixed_mode(structure, potential, lower, upper, path_a, *, force_tol=1.e-5, max_iters=300):
    """Move the upper grip on an explicit xyz path, relaxing all interior atoms."""
    low, high = np.asarray(lower), np.asarray(upper)
    path = np.asarray(path_a, float)
    if (tuple(structure.pbc) != (True,True,False) or not np.allclose(structure.lattice[:2,2], 0.)
            or any(m.shape != (len(structure),) or m.dtype.kind != "b" or not m.any()
                   for m in (low,high)) or np.any(low & high) or (low | high).all()
            or path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or np.any(path[0] != 0.)
            or not np.isfinite(path).all() or not 0 < force_tol < np.inf or max_iters <= 0):
        raise ValueError("Use disjoint fixed grips, mobile interior and finite xyz path from zero")
    cell = structure.copy()
    start = cell.cartesian_coords.copy()
    cell.selective_mask[low | high] = False
    labels = np.unique(np.round(start[:,2], 6), return_inverse=True)[1]
    area = abs(np.linalg.det(cell.lattice[:2,:2]))
    rows = []
    for shift in path:
        xyz = cell.cartesian_coords.copy()
        xyz[high] = start[high]+shift
        cell.cartesian_coords = xyz
        e, f, residual = _minimize(cell, potential, dict(force_tol=force_tol, max_iters=max_iters),
                                   "mixed-mode")
        plane = _plane(cell.cartesian_coords[:,2], low, high, labels)
        rows.append(dict(displacement_a=shift.tolist(), energy_ev=e, gap=plane,
                         traction_gpa=(-f[high].sum(0)/area*EV_PER_ANGSTROM_CUBED_TO_GPA).tolist(),
                         residual_ev_a=residual))
    return dict(samples=rows, final_structure=cell, **traction_work(
        path, [r["traction_gpa"] for r in rows], [r["energy_ev"] for r in rows],
        area_a2=area,
    ))


def traction_work(path_a, traction_gpa, energy_ev, *, area_a2):
    """Integrate signed work across an open or cyclic path, one area per interface.

    Path and traction have shape (samples, 3) in Cartesian order. The trapezoid
    multiplier includes the factor 0.1 for GPa Å to J/m². The residual includes
    discretization and dissipative changes, so it is not a surface free energy.
    """
    path = np.asarray(path_a, float)
    tr = np.asarray(traction_gpa, float)
    e = np.asarray(energy_ev, float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
            or tr.shape != path.shape or e.shape != (len(path),)
            or not all(np.isfinite(v).all() for v in (path, tr, e))
            or not 0 < area_a2 < np.inf):
        raise ValueError("Require finite Cartesian displacements, tractions and energy")
    work = .05*(tr[1:]+tr[:-1])*np.diff(path, axis=0)
    stored = float((e[-1]-e[0])*J_M2/area_a2)
    return dict(work_xyz_j_m2=work.sum(0).tolist(), energy_change_j_m2=stored,
                work_residual_j_m2=float(work.sum()-stored),
                closed=bool(np.allclose(path[-1], path[0])))


def indentation(depth_a, load_ev_a, *, radius_a, specimen_a):
    """Estimate nominal contact pressure from a rigid spherical cap and normal force."""
    h, f = np.asarray(depth_a,float), np.asarray(load_ev_a,float)
    box = np.asarray(specimen_a, float)
    if (h.ndim != 1 or h.shape != f.shape or not h.size or box.shape != (3,)
            or not np.isfinite(box).all() or not np.isfinite([h,f]).all()
            or not 0 < radius_a < np.inf or np.any(h <= 0.) or np.any(h >= radius_a)
            or np.any(box <= 0.) or h.max() >= box[2]):
        raise ValueError("Require a positive shallow cap depth, tip radius and specimen dimensions")
    radius = np.sqrt(h*(2*radius_a-h))
    if 2*radius.max() >= min(box[:2]):
        raise ValueError("Projected contact exceeds the lateral sample size")
    area = np.pi*radius**2
    return dict(nominal_pressure_gpa=f*EV_PER_ANGSTROM_CUBED_TO_GPA/area,
                projected_area_a2=area, radius_a=radius_a, specimen_a=box)


def crack_onset(specimens, *, growth_a, process_zone_a, relative_tol):
    """Estimate apparent mode-I initiation K from measured near-tip stresses.

    Each straight central crack has half-length a and total plate width W.
    Each row gives the current half-length, signed axial distances ahead
    of the right tip and opening stress normal to the crack. Fit only
    r in [process_zone, min(a, W/2-a)/10]. The leading elastic term gives
    K_I = sigma_yy sqrt(2 pi r) along theta=0. With sigma in GPa and r
    in angstrom the conversion to MPa sqrt(m) is 1e-2. This is a discrete
    onset estimate, not a plane-strain material toughness certification.
    """
    if (not np.isfinite([growth_a, process_zone_a, relative_tol]).all()
            or growth_a <= 0 or process_zone_a <= 0 or not 0 < relative_tol < 1
            or not specimens):
        raise ValueError("Supply a positive growth criterion and elastic fit window")
    records = []
    geometries = set()
    for plate in specimens:
        widths = float(plate["width_a"])
        history = plate["history"]
        a0 = float(history[0]["half_length_a"]) if history else 0.
        if (not np.isfinite([widths, a0]).all() or not 0 < a0 < widths/2
                or (widths, a0) in geometries):
            raise ValueError("Need distinct plates and a finite initial ligament")
        geometries.add((widths, a0))
        first, prior = None, a0
        for step, row in enumerate(history):
            a = float(row["half_length_a"])
            if not prior <= a < widths/2:
                raise ValueError("Require an ordered growth branch inside the plate")
            prior = a
            if a-a0 < growth_a:
                continue
            first = step
            break
        record = dict(width_a=widths, initial_half_length_a=a0, onset_step=first)
        records.append(record)
        if first is None:
            record["reason"] = "no_resolved_advance"
            continue
        # Use the last intact configuration. Post-jump relaxation can
        # abruptly unload the tip and cannot define the triggering stress.
        sample = history[first-1]
        a = float(sample["half_length_a"])
        r = np.asarray(sample["ahead_a"], float)
        sigma = np.asarray(sample["opening_gpa"], float)
        if (r.ndim != 1 or r.shape != sigma.shape or not np.isfinite([r, sigma]).all()
                or np.any(r <= 0) or np.any(np.diff(r) <= 0)):
            raise ValueError("Use increasing distances and matching finite stresses")
        keep = (r >= process_zone_a) & (10*r <= min(a, widths/2-a))
        if np.count_nonzero(keep) < 3:
            record["reason"] = "insufficient_elastic_interval"
            continue
        k = .01*sigma[keep]*np.sqrt(2*np.pi*r[keep])
        record["samples_mpa_sqrt_m"] = k.tolist()
        if np.min(k) <= 0 or np.ptp(k) > relative_tol*k.mean():
            record["reason"] = "no_positive_plateau"
            continue
        record["apparent_k_mpa_sqrt_m"] = float(k.mean())

    complete = len(records) == sum("apparent_k_mpa_sqrt_m" in r for r in records)
    # Independent series at fixed a and at fixed W are both necessary.
    sizes = {w for w, _ in geometries}
    cracks = {a for _, a in geometries}
    crossed = (min(len(sizes), len(cracks)) > 1
               and len(geometries) == len(sizes)*len(cracks))
    accepted = False
    if complete and crossed:
        values = np.array([r["apparent_k_mpa_sqrt_m"] for r in records])
        accepted = bool(np.ptp(values) <= relative_tol*values.mean())
    return dict(records=records, crossed=crossed, consistent=accepted,
                apparent_k_mpa_sqrt_m=float(values.mean()) if accepted else None)
