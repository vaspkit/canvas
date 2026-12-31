"""Small-data transfer experiments with ordered native labels."""
from collections import Counter
import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.potentials.factory import build_potential
from .dataset import geometry_key
from .pair_fit import evaluate, fit_lj, residual_labels, ResidualModel, teacher_frames


def _disjoint(fit, test):
    if (not fit or not test or
            {geometry_key(x[0]) for x in fit} & {geometry_key(x[0]) for x in test}):
        raise ValueError("Require nonempty, disjoint training and test geometries")


def two_level_fit(low, high, low_test, high_test, *, reference_ev, cutoff_a, scale_a,
                  level_settings):
    """Fit low labels, then high residuals on possibly different structures."""
    if (len(level_settings) != 2 or not all(level_settings)
            or level_settings[0] == level_settings[1]):
        raise ValueError("Supply two distinct method and energy-reference identifiers")
    _disjoint([*low, *high], [*low_test, *high_test])

    def fit(rows):
        return fit_lj(rows, cutoff_a=cutoff_a, scale_a=scale_a)["params"]

    low_params, direct = fit(low), fit(high)
    base = build_potential(low_params)
    delta = fit(residual_labels(high, base, reference_ev))
    restored = ResidualModel(base, build_potential(delta), reference_ev)
    return dict(low_params=low_params, residual_params=delta, high_only_params=direct,
                level_settings=level_settings, reference_ev=dict(reference_ev),
                low_rmse=evaluate(base, low_test), high_rmse=evaluate(restored, high_test),
                high_only_rmse=evaluate(build_potential(direct), high_test))


def distill_lj(teacher, structures, test, *, cutoff_a, scale_a):
    """Compress ordered teacher predictions into one fitted short-range pair model."""
    _disjoint([(s,) for s in structures], test)
    labels = teacher_frames(teacher, structures)
    fit = fit_lj(labels, cutoff_a=cutoff_a, scale_a=scale_a)
    student = build_potential(fit["params"])
    teacher_test = teacher_frames(teacher, [r[0] for r in test])
    return dict(fit=fit, teacher_reference=evaluate(teacher, test),
                student_reference=evaluate(student, test),
                student_teacher=evaluate(student, teacher_test))


def extend_references(frozen_model, old_ev, new_rows, replay, test):
    """Fit missing elemental reference shifts around a frozen species-capable model."""
    _disjoint([*new_rows,*replay], test)
    old = set(old_ev)
    new = sorted({el for row in new_rows for el in row[0].elements}-old)
    if (not old or not new or not replay or not np.isfinite(list(old_ev.values())).all()
            or any(set(row[0].elements)-old for row in replay)):
        raise ValueError("Provide existing references, old-only replay and new training species")
    design, target = [], []
    for s, e, _, _ in new_rows:
        counts = Counter(s.elements)
        if e is None or not np.isfinite(e):
            raise ValueError("New species need finite energy labels")
        design.append([counts[el] for el in new])
        target.append(e-frozen_model.compute(s)[0]-sum(old_ev[k]*counts[k] for k in old))
    shifts, _, rank, _ = np.linalg.lstsq(design,target,rcond=None)
    if rank != len(new):
        raise ValueError("Insufficient independent new compositions")
    ref = {**old_ev, **dict(zip(new,shifts.tolist()))}
    errors = dict(old=[], new=[], mixed=[], replay=[])
    combinations = {}
    for replaying, rows in ((True,replay),(False,test)):
        for s, e, _, _ in rows:
            elements = set(s.elements)
            if elements-set(ref) or e is None or not np.isfinite(e):
                raise ValueError("Uncovered evaluation species or invalid reference energy")
            bucket = "replay" if replaying else (
                "old" if elements <= old else "mixed" if elements & old else "new")
            pred = frozen_model.compute(s)[0]+sum(ref[el] for el in s.elements)
            delta = (pred-e)/len(s)
            errors[bucket].append(delta)
            if not replaying:
                # New-only mixtures remain under "new" for compatibility.
                # Their individual errors should not be hidden by pure-species fits.
                key = "+".join(sorted(elements))
                combinations.setdefault(key, []).append(delta)
    return dict(reference_ev=ref, inherited=sorted(old), added=new,
                species_rmse_ev_atom={
                    k: float(np.sqrt(np.mean(np.square(v))))
                    for k, v in combinations.items()
                },
                rmse_ev_atom={k: float(np.sqrt(np.mean(np.square(v)))) if v else None
                              for k,v in errors.items()})


def extend_nep4(records, parents):
    """Initialize new species from named, already trained NEP4 types.

    The GPUMD energy network stores one row of h*(d+2) values per element
    for h hidden units and descriptor width d. Its common energy bias (eV)
    and descriptor scales stay fixed. Each radial or angular block C[n,k,i,j]
    is copied as C[n,k,parent(i),parent(j)], preserving directed pairs.

    Return reloadable text lines plus a mask for parameters_flat only. Masked
    updates must preserve frozen coordinates even with optimizer weight decay.
    Inherited weights are initial guesses, not fitted cross-species labels.
    """
    from canvas.potentials.mlip.nep import parse_model

    if not isinstance(records, list) or not all(isinstance(x, str) for x in records):
        raise ValueError("Supply a list of NEP text records")
    header, old, _, _, _, _, hidden, values, width = parse_model(records)
    if (not isinstance(parents, dict) or not parents
            or set(parents) & set(old)
            or set(parents) - Structure.ELEMENT_TO_Z.keys()
            or any(parent not in old for parent in parents.values())):
        raise ValueError("Each new element requires an existing NEP parent type")
    species = [*old, *sorted(parents)]
    n, m = len(old), len(species)
    source = np.array([old.index(parents.get(el, el)) for el in species])
    new = np.arange(m) >= n
    row = hidden * (width + 2)
    cut = n * row
    ann = values[:cut].reshape(n, row)[source]
    # Flattening combines only the polynomial axes. The last two remain
    # ordered (central species, neighbour species), even for unlike pairs.
    pair = values[cut + 1:-width].reshape(-1, n, n)
    expanded = pair[:, source][:, :, source]
    mobile = np.broadcast_to(new[:, None] | new[None, :], expanded.shape)
    trainable = np.r_[np.repeat(new, row), False, mobile.ravel()]
    out = np.r_[ann.ravel(), values[cut], expanded.ravel(), values[-width:]]
    first = f"nep4 {m} " + " ".join(species)
    lines = [first, *header[1:], *(format(v, ".17g") for v in out)]
    return dict(records=lines, species=species, trainable=trainable.tolist())


def project_beads(frame, groups, species):
    """Mass-center mapping of compact unwrapped groups with exact net force."""
    s, _, forces, _ = frame
    if (not groups or len(groups) != len(species) or any(not len(g) for g in groups)
            or sorted(i for g in groups for i in g) != list(range(len(s)))
            or np.shape(forces) != (len(s),3) or not np.isfinite(forces).all()):
        raise ValueError("Provide a complete disjoint atom partition and all Cartesian forces")
    xyz = s.cartesian_coords
    centers, net = [], []
    for group in groups:
        idx = np.asarray(group, int)
        delta = minimum_image(xyz[idx]-xyz[idx[0]],s.lattice,s.pbc)
        pair = delta[:,None]-delta
        if not np.allclose(pair,minimum_image(pair,s.lattice,s.pbc),atol=1.e-8):
            raise ValueError("Mapping requires compact groups with unambiguous images")
        centers.append(xyz[idx[0]]+np.average(delta,axis=0,weights=s.masses[idx]))
        net.append(np.asarray(forces)[idx].sum(axis=0))
    coarse = Structure(s.lattice, list(species), np.array(centers), coords_are_cartesian=True,
                       pbc=s.pbc)
    return coarse, None, np.asarray(net), None


def projected_fit(train, tests, groups, species, *, cutoff_a, scale_a):
    """Match net bead forces and test a fixed map on independent state points.

    Each test contains atomistic frames, coarse samples, pressures in eV/Å³
    and temperatures in kelvin. Compare equilibrium pair distances by their
    1-Wasserstein distance (Å). The caller supplies total pressures including
    the kinetic term on each trajectory. Mapping forces does not determine
    the kinetic stress or a dynamical timescale.
    """
    from scipy.stats import wasserstein_distance

    if not train or not tests or len(species) < 2:
        raise ValueError("Provide training data and test states with at least two beads")
    rows = [project_beads(row, groups, species) for row in train]
    fit = fit_lj(rows, cutoff_a=cutoff_a, scale_a=scale_a, weights={"forces": 1.})
    model = build_potential(fit["params"])

    def distances(s):
        if list(s.elements) != list(species):
            raise ValueError("Coarse trajectory does not match the bead order")
        i, j = np.triu_indices(len(s), 1)
        dr = s.cartesian_coords[i]-s.cartesian_coords[j]
        return np.linalg.norm(minimum_image(dr, s.lattice, s.pbc), axis=1)

    states = {}
    for label, data in tests.items():
        raw = data["atomistic"]
        coarse = data["coarse"]
        _disjoint(train, raw)
        if not coarse:
            raise ValueError("Missing independent coarse trajectory")
        projected = [project_beads(row, groups, species) for row in raw]
        if any(tuple(s.pbc) != tuple(rows[0][0].pbc)
               for s in [*(r[0] for r in projected), *coarse]):
            raise ValueError("Use the same periodic axes in all states")
        errors = {}
        for key in ("pressure_ev_a3", "temperature_k"):
            left, right = map(np.asarray, data[key])
            if (left.shape != (len(raw),) or right.shape != (len(coarse),)
                    or not all(np.isfinite(v).all() for v in (left, right))
                    or (key == "temperature_k" and min(left.min(), right.min()) < 0)):
                raise ValueError(f"Require matching finite state histories for {key}")
            errors["delta_"+key] = float(right.mean()-left.mean())
        reference = np.concatenate([distances(row[0]) for row in projected])
        sample = np.concatenate([distances(s) for s in coarse])
        states[label] = dict(
            force_rmse_ev_a=evaluate(model, projected)["forces"],
            pair_distance_w1_a=float(wasserstein_distance(reference, sample)),
            reference_frames=len(raw), coarse_frames=len(coarse), **errors,
        )
    return dict(fit=fit, states=states, dynamic_time_scale=None)


def compare_field_runs(runs, *, required, holdout_id):
    """Compare equal-budget field experiments only on a shared labeled holdout."""
    expected = {"original", "fine_tuned", "from_scratch"}
    if set(runs) != expected or not holdout_id or not required:
        raise ValueError("Require a named holdout and all three comparison runs")
    budgets = [runs[k]["training_budget"] for k in ("fine_tuned", "from_scratch")]
    if budgets[0] != budgets[1] or not 0 < budgets[0] < np.inf:
        raise ValueError("Use the same positive training budget")
    for record in runs.values():
        if (record["holdout_id"] != holdout_id or not record["independent"]
                or record["derivatives_checked"] is not True):
            raise ValueError("Holdout mismatch, leakage or missing field derivative checks")
    rows = []
    for key in required:
        errors = {}
        for name, run in runs.items():
            value = run["rmse"].get(key)
            if type(value) not in (int, float) or not 0 <= value < np.inf:
                raise ValueError(f"Missing response {key} in {name}")
            errors[name] = value
        rows.append(dict(response=key, errors=errors,
                         scratch_delta=errors["from_scratch"]-errors["fine_tuned"]))
    return dict(holdout_id=holdout_id, training_budget=budgets[0], comparison=rows)
