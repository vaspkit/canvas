"""Zero-temperature continuation, branch diagnostics and cyclic electrical work."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from canvas.core.structure import write_extxyz
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.json_files import atomic_write, digest_file, read_json

from .bias import field_point, response


def protocol(p):
    """Validate an ordered sweep or generate positive-peak-first cycles in V/Å."""
    explicit = p.get("field_values")
    peak = p.get("field_max")
    if (explicit is None) == (peak is None):
        raise ValueError("Specify exactly one of field_max and field_values")
    if any(p.get("electric_field") or ()):
        raise ValueError("Omit electric_field for a hysteresis loop")
    for key, default, minimum in (
        ("field_cycles", 1, 1),
        ("warmup_cycles", 0, 0),
        ("half_steps", 10, 2),
        ("field_refinements", 2, 0),
    ):
        n = p.setdefault(key, default)
        if type(n) is not int or n < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key, default in (
        ("jump_threshold", 0.25),
        ("plateau_tol", 0.02),
        ("closure_tol", 0.01),
    ):
        value = p.setdefault(key, default)
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError(f"{key} must be in (0, 1)")
    if explicit is not None:
        if p["warmup_cycles"] or p["field_cycles"] != 1 or p["half_steps"] != 10:
            raise ValueError("Cycle generators conflict with explicit field_values")
        if (
            not isinstance(explicit, (tuple, list))
            or len(explicit) < 2
            or any(type(x) not in (int, float) or not np.isfinite(x) for x in explicit)
        ):
            raise ValueError("Expected a finite signed field sequence in V/Å")
        if not np.any(np.diff(explicit)):
            raise ValueError("A constant field cannot define a branch")
        return list(explicit)
    if type(peak) not in (int, float) or not np.isfinite(peak) or peak <= 0:
        raise ValueError("field_max must be finite and positive in V/Å")
    n = p["half_steps"]
    if n % 2:
        raise ValueError("half_steps must be even to sample zero field")
    down = np.linspace(peak, -peak, n + 1)
    down[n // 2] = 0.0
    period = np.r_[down[1:], -down[1:]].tolist()
    return [peak] + period * (p["warmup_cycles"] + p["field_cycles"])


def _branch(x, y, offset, p, scale):
    """Locate signed zeros on one monotone branch without fitting across jumps."""
    jumps = np.abs(np.diff(y)) > p["jump_threshold"] * scale
    candidates = []
    for i in range(len(x)):
        if y[i] == 0:
            candidates.append([x[i], x[i]])
        if i == 0 or y[i] * y[i - 1] >= 0:
            continue
        if jumps[i - 1]:
            candidates.append(sorted([x[i - 1], x[i]]))
        else:
            root = x[i] - y[i] * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
            candidates.append([root, root])
    zero = list(y[x == 0])
    for i in np.flatnonzero(x[1:] * x[:-1] < 0):
        if not jumps[i]:
            zero.append(y[i] - x[i] * (y[i + 1] - y[i]) / (x[i + 1] - x[i]))
    reversal = bool(y.min() < 0 < y.max())
    nonzero = np.sign(y[y != 0])
    interval = candidates[0] if len(candidates) == 1 and reversal else None
    # A narrow adaptive interval at the end is not evidence for saturation.
    end = abs(x - x[-1]) <= 0.2 * abs(x[-1] - x[0])
    plateau = (
        len(np.unique(x[end])) >= 3
        and abs(y[-1]) > 0
        and np.ptp(y[end]) <= p["plateau_tol"] * abs(y[-1])
    )
    return dict(
        start=offset,
        end=offset + len(x) - 1,
        sweep="up" if x[-1] > x[0] else "down",
        zero_field_p=zero[0] if len(zero) == 1 else None,
        zero_field_samples=zero,
        crossing_candidates_v_a=candidates,
        reversal=reversal,
        ec_interval_v_a=interval,
        pr=None,
        ec_width_v_a=interval[1] - interval[0] if interval is not None else None,
        reversal_count=int(np.count_nonzero(np.diff(nonzero))),
        reason=(
            "no_reversal"
            if not reversal
            else "multiple_crossings"
            if len(candidates) != 1
            else "jump_bracket"
            if interval[0] != interval[1]
            else "continuous_crossing"
        ),
        ec_v_a=interval[0] if interval and interval[0] == interval[1] else None,
        jump_indices=(np.flatnonzero(jumps) + offset + 1).tolist(),
        endpoint_p=y[-1],
        plateau_p=y[-1] if plateau else None,
    )


def _storage(x, polarization, offset, work):
    """Split a closed loop by field sign and increasing/decreasing magnitude.

    E in V/angstrom. The conjugate density uses the initial reference
    measure, so 1e10 * E dP gives J per m, m² or m³, respectively.
    """
    result = dict(status="incomplete_branches", efficiency_percent=None,
                  peak_field_v_a=float(max(abs(x))),
                  max_step_v_a=float(max(abs(np.diff(x)))))
    if not np.any(x == 0) or np.any(x[:-1] * x[1:] < 0):
        return result
    increments = 5e9 * (x[:-1] + x[1:]) * np.diff(polarization)
    slope = np.diff(abs(x))
    if np.any((slope == 0) & (increments != 0)):
        return result
    branches = []
    for sign in (1, -1):
        side = sign * (x[:-1] + x[1:]) > 0
        if not side.any():
            continue
        charge = np.flatnonzero(side & (slope > 0))
        discharge = np.flatnonzero(side & (slope < 0))
        if not charge.size or not discharge.size:
            return result
        peak = np.argmax(sign * x)
        zero = discharge[x[discharge + 1] == 0]
        if len(zero) != 1:
            return result
        pmax = float(polarization[peak])
        pr = float(polarization[zero[0] + 1])
        branches.append(dict(
            field_sign=sign, charge_edges=(offset + charge).tolist(),
            discharge_edges=(offset + discharge).tolist(), p_at_peak=pmax,
            p_remanent=pr, delta_p=pmax - pr,
            input_work=float(increments[charge].sum()),
            recovered_work=float(-increments[discharge].sum()),
        ))
    total = sum(b["input_work"] for b in branches)
    recovered = sum(b["recovered_work"] for b in branches)
    loss = total - recovered
    result.update(branches=branches, input_work=total, recovered_work=recovered,
                  loss=loss, work_residual=float(loss - work))
    tol = 1e-12 * max(abs(total), abs(recovered), abs(work))
    if abs(loss - work) > tol or total <= 0 or recovered < 0 or loss < -tol:
        result["status"] = "inconsistent_work"
    else:
        result.update(status="integrated", efficiency_percent=100 * recovered / total)
    return result


def analyze(rows, direction, dim, p, reference_measure):
    """Integrate E dM per reference measure. Include only paired closed branches."""
    x = np.array([r["signed_field_v_a"] for r in rows], float)
    polar = np.array([r["polarization"] for r in rows])
    y = polar @ direction
    conjugate = y * np.array([r["measure"] for r in rows]) / reference_measure
    scale = max(np.max(abs(y)), np.finfo(float).tiny)
    changes = np.flatnonzero(np.diff(x))
    signs = np.sign(np.diff(x)[changes])
    turns = changes[1:][signs[1:] != signs[:-1]]
    cuts = [0, *turns.tolist(), len(x) - 1]
    branches = [
        _branch(x[i : j + 1], y[i : j + 1], i, p, scale) for i, j in zip(cuts, cuts[1:])
    ]
    # Skip an initial partial poling ramp when it terminates at an extremum.
    first = int(len(branches) > 2 and x[0] != x[cuts[2]] and x[cuts[1]] == x[cuts[3]])
    cycles = []
    for b in range(first, len(branches) - 1, 2):
        i, j = cuts[b], cuts[b + 2]
        a, z = rows[i], rows[j]
        lattice = np.asarray(a["lattice_a"])
        residual = np.linalg.solve(lattice, z["lattice_a"]) - np.eye(3)
        delta = np.asarray(z["fractional"]) - a["fractional"]
        periodic = np.array(a["pbc"], bool)
        delta -= delta[0]
        delta[:, periodic] -= np.rint(delta[:, periodic])
        error = dict(
            polarization=float(np.linalg.norm(polar[i] - polar[j]) / scale),
            lattice=float(np.max(abs(residual))),
            sites=float(np.max(abs(delta))),
        )
        closed = x[i] == x[j] and max(error.values()) <= p["closure_tol"]
        work = None
        if closed:
            work = 1e10 * np.dot(
                0.5 * (x[i:j] + x[i + 1 : j + 1]), np.diff(conjugate[i : j + 1])
            )
        warm = len(cycles) < p["warmup_cycles"]
        pair = branches[b : b + 2]
        saturated = bool(
            closed
            and all(r["plateau_p"] is not None and r["reversal"] for r in pair)
            and pair[0]["endpoint_p"] * pair[1]["endpoint_p"] < 0
        )
        for branch in pair:
            branch["pr"] = branch["zero_field_p"] if saturated and not warm else None
            branch["cycle"] = len(cycles)
            branch["warmup"] = warm
        area = abs(work) if closed and not warm else None
        previous = cycles[-1]["area"] if cycles else None
        cycles.append(
            dict(
                branches=[b, b + 1],
                warmup=warm,
                closed=bool(closed),
                closure_error=error,
                plateau_pair=saturated,
                signed_work=work,
                storage=(_storage(x[i:j+1], conjugate[i:j+1], i, work)
                         if closed and not warm else None),
                reason="warmup" if warm else "closed" if closed else "closure_failed",
                repeat_p_error=None
                if not cycles
                else float(
                    np.linalg.norm(
                        polar[j] - polar[cuts[cycles[-1]["branches"][-1] + 1]]
                    )
                ),
                area=area,
                area_change=None
                if previous is None or area is None
                else area - previous,
            )
        )
    return dict(
        branches=branches,
        cycles=cycles,
        area_unit={1: "J/m", 2: "J/m²", 3: "J/m³"}[dim],
        projected_p=y.tolist(),
        poling_branch=0 if first else None,
        reversals=sum(
            r["reversal_count"] for r in branches[first:] if not r.get("warmup", False)
        ),
        status="closed"
        if cycles
        and cycles[-1]["closed"]
        and cycles[-1]["branches"][-1] == len(branches) - 1
        else "open",
    )


def _digest(rows, pending):
    """Bind the continuation stack to the accepted states in the checkpoint."""
    payload = json.dumps([rows, pending], sort_keys=True, allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def run_loop(struct, potential, p, prefix, result, direction):
    """Checkpoint accepted points. Subdivide a suspected jump from its left state."""
    from canvas.polarization.normalization import periodic_measure

    if any(potential.electric_field):
        raise ValueError("Start hysteresis with a zero-field backend")
    requested = protocol(p)
    from .schema import FERROELECTRICITY_SPECS, GRID_SPECS, POLAR_SPECS, WALL_SPECS

    # Sampling controls do not change a field loop or its checkpoint identity.
    controls = {
        s.name: p.get(s.name, s.default)
        for s in FERROELECTRICITY_SPECS
        if s not in POLAR_SPECS + GRID_SPECS + WALL_SPECS
    }
    identity = calculation_identity(struct, potential, controls, "ferroelectricity")
    pending = [[x, 0] for x in reversed(requested)]
    checkpoint = Path(f"{prefix}_loop_checkpoint.json")
    rows = []
    if p.get("resume_calc") or p.get("resume"):
        saved = read_json(checkpoint)
        validate_checkpoint_identity(saved, identity)
        rows, pending = saved["states"], saved["pending"]
        if saved.get("state_hash") != _digest(rows, pending):
            raise ValueError("Corrupted field history or pending field schedule")

    def restore(row):
        frame = struct.copy()
        frame.lattice = np.asarray(row["lattice_a"])
        frame.frac_coords = np.asarray(row["fractional"])
        return frame

    def save(reason=None):
        atomic_write(
            checkpoint,
            dict(
                calculation_identity=identity,
                states=rows,
                pending=pending,
                state_hash=_digest(rows, pending),
                failure=reason,
            ),
        )

    current = restore(rows[-1]) if rows else struct.copy()
    save()
    while pending:
        value, depth = pending[-1]
        try:
            trial, state = field_point(
                struct, current.copy(), potential, p, direction, value
            )
        except (RuntimeError, ValueError, FloatingPointError) as error:
            save(dict(field_v_a=value, reason=str(error), accepted=len(rows)))
            raise
        if rows and depth < p["field_refinements"]:
            prev = rows[-1]
            left = prev["signed_field_v_a"]
            mid = (left + value) / 2
            old = direction @ prev["polarization"]
            new = direction @ state["polarization"]
            peak = max(abs(new), *(abs(direction @ r["polarization"]) for r in rows))
            if mid not in (left, value) and (
                old * new < 0 or abs(new - old) > p["jump_threshold"] * peak
            ):
                pending[-1] = [value, depth + 1]
                pending.append([mid, depth + 1])
                continue
        current = trial
        field_model = potential.with_field(direction * value)
        _, _, stress = field_model.compute(current, True, True)
        state.update(
            stress_ev_a3=None if stress is None else np.asarray(stress).tolist(),
            signed_field_v_a=value,
            refinement=depth,
            fractional=current.frac_coords.tolist(),
            pbc=list(map(bool, current.pbc)),
        )
        pending.pop()
        rows.append(state)
        save()
    dim, measure = periodic_measure(struct)
    report = analyze(rows, direction, dim, p, measure)
    _, start_p = response(struct, potential)
    model = getattr(potential, "model_path", None)
    for index, branch in enumerate(report["branches"]):
        for row in rows[branch["start"] : branch["end"] + 1]:
            if index not in row.setdefault("branches", []):
                row["branches"].append(index)
    result.update(
        schema_version="1.0",
        status=report["status"],
        units=dict(
            field="V/Å",
            work=report["area_unit"],
            energy="eV/cell",
            stress="eV/Å³ (simulation cell)",
            polarization=result["polarization_unit"],
        ),
        conditions={
            s.name: p.get(s.name, s.default)
            for s in FERROELECTRICITY_SPECS
            if s.name.startswith("field_")
            or s.name
            in (
                "half_steps",
                "warmup_cycles",
                "switch_force_tol",
                "switch_steps",
                "jump_threshold",
                "plateau_tol",
                "closure_tol",
            )
        },
        provenance=dict(
            model_sha256=digest_file(model) if model else None,
            head=getattr(potential, "dataset_type", None),
        ),
        initial_polarization=start_p.tolist(),
        elements=list(struct.elements),
        initial_projection=float(direction @ start_p),
        reference_measure=measure,
        requested_fields_v_a=requested,
        field_values_v_a=[r["signed_field_v_a"] for r in rows],
        states=rows,
        loop=report,
    )
    np.savetxt(
        f"{prefix}_loop.dat",
        [
            [
                r["signed_field_v_a"],
                *r["polarization"],
                r["energy_ev"],
                direction @ r["strain"] @ direction,
            ]
            for r in rows
        ],
        header=f"E(V/A) Px Py Pz ({result['polarization_unit']}) H(eV/cell) strain",
        encoding="utf-8",
    )
    write_extxyz(
        f"{prefix}_field.extxyz",
        [restore(r) for r in rows],
        energies=[r["energy_ev"] for r in rows],
    )
    result.structure = current
