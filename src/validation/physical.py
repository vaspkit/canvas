"""Small, deterministic physics challenges for a supplied interatomic potential."""

import numpy as np

from canvas.core.structure import Structure

from .physics import consistency, nve, transformed


def _positive(value):
    return type(value) in (int, float) and 0 < value < np.inf


def _pair(model, elements, cfg, step):
    """Probe an isolated pair along x. The second force is -dE/dr in eV/Å."""
    fields = {"elements", "distances_a", "cutoff_a", "repulsive_until_a"}
    if not isinstance(cfg, dict) or cfg.keys() - fields:
        raise ValueError("Invalid pair specification")
    pair = cfg.get("elements")
    radii = cfg.get("distances_a")
    cutoff = cfg.get("cutoff_a")
    core = cfg.get("repulsive_until_a")
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(x, str) and x in elements for x in pair)
        or not isinstance(radii, list)
        or len(radii) < 2
        or not all(_positive(r) for r in radii)
        or min(radii) <= 2 * step
        or min(np.diff(radii)) <= 0
        or not _positive(cutoff)
        or cutoff <= 4 * step
        or not _positive(core)
        or not radii[0] <= core < cutoff
        or radii[-1] <= cutoff
    ):
        raise ValueError("Use increasing pair radii from the core beyond cutoff")
    real = getattr(model, "cutoff", None)
    if real is None:
        real = getattr(getattr(model, "_calculator", None), "r_max", None)
    if real is not None and not np.isclose(real, cutoff, atol=1e-8, rtol=1e-7):
        raise ValueError("Pair cutoff differs from the loaded potential")
    box = np.eye(3) * (2 * radii[-1] + 10)
    cache = {}

    def evaluate(r):
        if r not in cache:
            sample = Structure._from_native(
                box,
                elements=pair,
                coords=[[0.0, 0.0, 0.0], [r, 0.0, 0.0]],
                coords_are_cartesian=True,
                pbc=[False] * 3,
            )
            e, f, _ = model.compute(sample, compute_stress=False)
            if not np.isfinite(e) or not np.isfinite(f).all():
                raise ValueError("Nonfinite pair energy or force")
            cache[r] = np.array([e, f[1, 0]], float)
        return cache[r]

    points = []
    for r in radii:
        e, f = evaluate(r)
        point = dict(r_a=r, energy_ev=e, radial_force_ev_a=f)
        if abs(r - cutoff) > step:
            derivatives = []
            for h in (step, step / 2):
                (em, fm), (ep, fp) = evaluate(r - h), evaluate(r + h)
                # U''=-F', U'''=-F''. A cutoff crossing cannot certify either.
                derivatives.append(
                    dict(
                        step_a=h,
                        force_error_ev_a=abs(f + (ep - em) / (2 * h)),
                        curvature_ev_a2=(fm - fp) / (2 * h),
                        third_ev_a3=(2 * f - fp - fm) / h**2,
                    )
                )
            point["derivatives"] = derivatives
        points.append(point)
    jumps = []
    for h in (step, step / 2):

        def edge(sign):
            # One-sided quadratic extrapolation using r_c ± (1,2,3)h.
            # Return U,F and d²U/dr² at the edge without sampling r_c.
            a, b, c = [evaluate(cutoff + sign * i * h) for i in (1, 2, 3)]
            curvature = sign * (5 * a[1] - 8 * b[1] + 3 * c[1]) / (2 * h)
            return np.r_[3 * a - 3 * b + c, curvature]

        energy, force, curvature = edge(1) - edge(-1)
        jumps.append(
            dict(
                step_a=h, energy_ev=energy, force_ev_a=force, curvature_ev_a2=curvature
            )
        )
    return dict(
        elements=pair,
        cutoff_a=cutoff,
        repulsive_until_a=core,
        cutoff_verified=real is not None,
        points=points,
        right_minus_left=jumps,
        repulsive=all(x["radial_force_ev_a"] > 0 for x in points if x["r_a"] <= core),
        tail_force_ev_a=abs(points[-1]["radial_force_ev_a"]),
    )


def _stress_cases(cell, model, cfg):
    """Clamped perturbations. Energies alone do not certify phase stability."""
    from canvas.active_learning.target_stencils import _additional

    states = []
    for scale in cfg.get("scales", []):
        if not _positive(scale):
            raise ValueError("Positive linear cell scales required")
        # Scale only the periodic subspace, preserving open normal lengths.
        rows = cell.lattice[np.asarray(cell.pbc)]
        if not len(rows):
            raise ValueError("Cell scaling requires periodic directions")
        projector = np.linalg.pinv(rows) @ rows
        sample = transformed(cell, np.eye(3) + (scale - 1) * projector)
        states.append(("strain", scale, sample))
    if "displacements_a" in cfg:
        rng = np.random.default_rng(cfg.get("seed", 42))
        for width in cfg["displacements_a"]:
            if not _positive(width):
                raise ValueError("Specify positive Cartesian displacement widths")
            noise = rng.normal(0, width, (len(cell), 3))
            states.append(("disorder", width, transformed(cell, np.eye(3), noise)))
    if "vacancies" in cfg:
        defects = _additional(cell, "defect", {"vacancies": cfg["vacancies"]})
        states.extend(zip(["vacancy"] * len(defects), cfg["vacancies"], defects))
    for axis in cfg.get("open_axes", []):
        if type(axis) is not int or axis not in range(3) or not cell.pbc[axis]:
            raise ValueError("Open a periodic axis by zero-based index")
        mask = list(cell.pbc)
        mask[axis] = False
        slab = Structure._from_native(
            cell.lattice,
            elements=list(cell.elements),
            frac_coords=cell.frac_coords,
            pbc=mask,
        )
        states.append(("cleavage", axis, slab))
    results = []
    for kind, value, sample in states:
        e, f, stress = model.compute(sample, compute_stress=all(sample.pbc))
        row = dict(
            kind=kind,
            value=value,
            atoms=len(sample),
            energy_ev_atom=e / len(sample),
            peak_force_ev_a=np.linalg.norm(f, axis=1).max(),
        )
        if all(sample.pbc):
            row["pressure_ev_a3"] = -np.trace(stress) / 3
        if not np.isfinite(
            [e, row["peak_force_ev_a"], row.get("pressure_ev_a3", 0)]
        ).all():
            raise ValueError("Nonfinite structural response")
        results.append(row)
    return results


def run_physical(cell, potential, settings, folder):
    """Assess each application only against the limits explicitly supplied."""
    fields = {
        "pairs",
        "step_a",
        "scales",
        "displacements_a",
        "vacancies",
        "seed",
        "open_axes",
        "nve",
        "checks",
        "phase",
    }
    if settings.keys() - fields:
        raise ValueError("Unknown physical test setting")
    h = settings.get("step_a", 1.0e-4)
    if not _positive(h) or h > 0.01:
        raise ValueError("Use a derivative step in (0, 0.01] angstrom")
    if "seed" in settings and (
        "displacements_a" not in settings
        or type(settings["seed"]) is not int
        or settings["seed"] < 0
    ):
        raise ValueError("Disorder needs a nonnegative integer seed")
    for key in ("scales", "displacements_a", "vacancies", "open_axes", "pairs"):
        if key in settings and (
            not isinstance(settings[key], list) or not settings[key]
        ):
            raise ValueError(f"Supply a nonempty list for {key}")
    info = consistency(
        cell.copy(),
        potential,
        dict(
            check_stress=bool(any(cell.pbc)),
            check_symmetry=True,
            check_forces=True,
            displacement=h,
            strain_step=1.0e-5,
        ),
    )
    metrics = dict(force_error_ev_a=info["force_max_error_eV_A"])
    if any(cell.pbc):
        metrics["stress_error_ev_a3"] = info["stress_max_error_eV_A3"]
    for field in ("energy_eV_atom", "force_eV_A"):
        metrics["symmetry_" + field.lower()] = max(
            info[name][field] for name in ("rotation", "translation", "permutation")
        )
    pairs = [
        _pair(potential, cell.elements, spec, h) for spec in settings.get("pairs", [])
    ]
    if pairs:
        metrics.update(
            failed_cores=sum(not row["repulsive"] for row in pairs),
            tail_force_ev_a=max(x["tail_force_ev_a"] for x in pairs),
        )
        for name in ("energy_ev", "force_ev_a", "curvature_ev_a2"):
            metrics["jump_" + name] = max(
                abs(x["right_minus_left"][-1][name]) for x in pairs
            )
        steps = [
            p["derivatives"]
            for row in pairs
            for p in row["points"]
            if "derivatives" in p
        ]
        if steps:
            for field in ("curvature_ev_a2", "third_ev_a3"):
                metrics["step_change_" + field] = max(
                    abs(a[field] - b[field]) for a, b in steps
                )
    cases = _stress_cases(cell, potential, settings)
    if cases:
        metrics["peak_force_ev_a"] = max(x["peak_force_ev_a"] for x in cases)
    report = dict(consistency=info, pairs=pairs, challenges=cases, metrics=metrics)
    if "phase" in settings:
        from canvas.active_learning.target_stencils import _additional
        from .extended import _phase_excess

        cfg = settings["phase"]
        if not isinstance(cfg, dict) or set(cfg) != {"path", "expected_sign"}:
            raise ValueError("Supply phase path and expected_sign list")
        energies = _phase_excess(cell, potential, _additional(cell, "phase", cfg))
        if not np.isfinite(energies).all():
            raise ValueError("Nonfinite phase energy")
        sign = np.sign(energies)
        expect = np.asarray(cfg["expected_sign"])
        if (
            expect.shape != sign.shape
            or expect.dtype.kind not in "iu"
            or not np.isin(expect, [-1, 0, 1]).all()
        ):
            raise ValueError("Use one relative ordering sign per comparison")
        metrics["ordering_errors"] = int(np.sum(sign != expect))
        report["phase"] = dict(excess_ev_atom=energies, expected_sign=expect)
    if "nve" in settings:
        cfg = settings["nve"]
        if (
            not isinstance(cfg, dict)
            or set(cfg) != {"md_steps", "temperature", "time_step"}
            or type(cfg["md_steps"]) is not int
            or not 1 <= cfg["md_steps"] <= 10000
            or not _positive(cfg["temperature"])
            or not _positive(cfg["time_step"])
            or len(cell) < 2
            or not np.all(cell.selective_mask)
        ):
            raise ValueError("NVE needs positive controls and >=2 unconstrained sites")
        report["nve"] = nve(cell, potential, cfg)
        metrics["drift_ev_atom"] = report["nve"][0]["max_abs_eV_atom"]
    checks = settings.get("checks", {})
    if not isinstance(checks, dict):
        raise ValueError("Use named application limits")
    report["applications"] = {}
    for task, limits in checks.items():
        if (
            not task
            or not isinstance(limits, dict)
            or not limits
            or any(
                not k or type(v) not in (int, float) or not 0 <= v < np.inf
                for k, v in limits.items()
            )
        ):
            raise ValueError("Expected finite nonnegative bounds per application")
        missing = sorted(limits.keys() - metrics.keys())
        failed = sorted(k for k in limits if k in metrics and metrics[k] > limits[k])
        status = "warning" if failed else "insufficient" if missing else "within_limits"
        report["applications"][task] = dict(
            status=status,
            missing=missing,
            exceeded=failed,
            limits=limits,
        )
    return report
