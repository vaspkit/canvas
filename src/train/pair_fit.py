"""Linear, identifiable shifted-LJ fits using the production calculator."""
import numpy as np

from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from .dataset import geometry_key


def _observations(frame):
    s, e, f, stress = frame
    for name, value, shape in [("energy", e, ()), ("forces", f, (len(s), 3)),
                               ("stress", stress, (3, 3))]:
        if value is None:
            continue
        a = np.asarray(value, float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid {name} label on the ordered structure")
        if name == "stress" and not np.allclose(a, a.T):
            raise ValueError("Use symmetric tensile stress in eV/A^3")
        yield name, a.ravel()


def teacher_frames(teacher, structures):
    """Evaluate matched single-point labels directly, preserving the atom order."""
    rows = []
    for s in structures:
        snapshot = s.copy()
        row = (snapshot, *teacher.compute(snapshot))
        if (geometry_key(snapshot) != geometry_key(s)
                or list(snapshot.elements) != list(s.elements)
                or not np.array_equal(snapshot.frac_coords, s.frac_coords)):
            raise ValueError("Model modified the reference geometry")
        if not dict(_observations(row)):
            raise ValueError("Empty teacher labels")
        rows.append(row)
    return rows


def residual_labels(frames, baseline, reference_ev):
    """Re-evaluate a fixed baseline on the exact high-level frames."""
    if not frames:
        raise ValueError("Provide labeled structures")
    low = teacher_frames(baseline, [row[0] for row in frames])
    residual = []
    for high, base in zip(frames, low):
        s = high[0]
        if any(el not in reference_ev or not np.isfinite(reference_ev[el]) for el in s.elements):
            raise ValueError("Supply a high-minus-low energy reference for every element")
        offset = sum(reference_ev[el] for el in s.elements)
        fields = [s]
        for i in range(1, 4):
            if high[i] is None:
                fields.append(None)
            elif base[i] is None or np.shape(high[i]) != np.shape(base[i]):
                raise ValueError("Missing or incompatible baseline response")
            else:
                d = np.subtract(high[i], base[i])
                fields.append(float(d-offset) if i == 1 else d)
        residual.append(tuple(fields))
    return residual


class ResidualModel:
    """Fixed model plus a learned correction and explicit atomic energy offsets."""

    def __init__(self, baseline, residual, reference_ev):
        from copy import deepcopy
        self.baseline = deepcopy(baseline)
        self.residual = residual
        self.reference_ev = dict(reference_ev)

    def compute(self, struct, compute_forces=True, compute_stress=True):
        args = dict(compute_forces=compute_forces, compute_stress=compute_stress)
        a = self.baseline.compute(struct, **args)
        b = self.residual.compute(struct, **args)
        offset = sum(self.reference_ev[el] for el in struct.elements)
        return (float(a[0]+b[0]+offset),
                None if a[1] is None or b[1] is None else a[1]+b[1],
                None if a[2] is None or b[2] is None else a[2]+b[2])


def fit_lj(frames, *, cutoff_a, scale_a, weights=None, properties=()):
    """Fit positive repulsion and attraction amplitudes at a fixed cutoff.

    A property is a linear stencil on total energies, with a target, unit
    and positive inverse-variance weight. Labels omitted as None stay absent.
    """
    weights = dict(energy=1., forces=1., stress=1.) if weights is None else weights
    if (not frames or set(weights)-{"energy", "forces", "stress"}
            or any(not 0 < w < np.inf for w in weights.values())):
        raise ValueError("Require frames and positive finite loss weights")
    basis = [LennardJonesPotential(1., scale_a*r, cutoff_a) for r in (1., 2**(1/6))]
    design, energy = {}, []
    for frame in frames:
        s = frame[0]
        sample = [dict(_observations((s, *m.compute(s)))) for m in basis]

        def columns(name):
            a, b = (row[name] for row in sample)
            repulsive = .5*b-a
            return np.column_stack((repulsive, a-repulsive))

        energy.append(columns("energy")[0])
        for name, target in _observations(frame):
            if name in weights:
                design.setdefault(name, []).append(np.column_stack((columns(name), target)))
    units = dict(energy="eV", forces="eV/Å", stress="eV/Å³")
    factors = dict(weights)
    for item in properties:
        name, stencil = item["name"], np.asarray(item["stencil"], float)
        if (name in units or not item["unit"] or stencil.shape != (len(frames),)
                or not np.isfinite(stencil).all() or not np.isfinite(item["target"])
                or not 0 < item["weight"] < np.inf):
            raise ValueError("Property needs a unique name, unit, finite target, stencil and weight")
        design[name] = [np.r_[stencil @ energy, item["target"]][None, :]]
        units[name], factors[name] = item["unit"], item["weight"]
    if not design:
        raise ValueError("No observed training targets")
    rows = {name: np.vstack(block) for name, block in design.items()}
    matrix = np.vstack([block*np.sqrt(factors[name]/len(block))
                        for name, block in rows.items()])
    coef, _, rank, singular = np.linalg.lstsq(matrix[:, :2], matrix[:, 2], rcond=None)
    if rank < 2 or np.min(coef) <= 0.:
        raise ValueError("No identifiable positive LJ solution for these labels")
    loss = {}
    for name, block in rows.items():
        x, y = block[:, :2], block[:, 2]
        error = x @ coef - y
        grad = 2*factors[name]*x.T @ error / len(error)
        loss[name] = dict(unit=units[name], weight=factors[name],
                          rmse=float(np.sqrt(np.mean(error**2))),
                          gradient=grad.tolist())
    params = dict(potential_type="lj", lj_epsilon=float(coef[1]**2/coef[0]),
                  lj_sigma=float(scale_a*(coef[0]/coef[1])**(1/6)),
                  lj_cutoff=float(cutoff_a))
    return dict(params=params, coefficients=coef.tolist(), loss=loss,
                condition_number=float(singular[0]/singular[-1]))


def fit_manybody(frames, template, *, family, weights=None, properties=()):
    """Fit positive elemental SW (A, lambda) or Tersoff (A, B) amplitudes.

    At fixed range, shape and angular parameters, all three observables
    y = (E [eV], F [eV/Å], tensile stress [eV/Å³]) depend linearly on the
    two amplitudes. Each (n_scalar, 2) block is evaluated by the production
    calculator. The loss is the weighted sum of per-observable mean squares.
    Intercepts and species mixing are deliberately excluded. A hard radial
    cutoff does not provide a continuous force and cannot be fitted here.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from canvas.potentials.empirical.manybody import _read_parameters
    from canvas.potentials.empirical.sw import SWPotential
    from canvas.potentials.empirical.tersoff import TersoffPotential

    if family == "sw":
        cls, columns, names = SWPotential, [6, 3], ["A", "lambda"]
    elif family == "tersoff":
        cls, columns, names = TersoffPotential, [13, 9], ["A", "B"]
    else:
        raise ValueError("Expected sw or tersoff")
    table = _read_parameters(Path(template), cls.width)
    labels, fixed = next(iter(table.items()))
    if len(table) != 1 or len(set(labels)) != 1:
        raise ValueError("Require a single elemental triplet")
    if ((family == "sw" and (fixed[-1] != 0 or fixed[4] <= 0)) or
            (family == "tersoff" and fixed[11] <= 0)):
        raise ValueError("Require a smooth physical cutoff")

    def render(amplitudes):
        row = fixed.copy()
        row[columns] = amplitudes
        return " ".join((*labels, *(format(x, ".17g") for x in row))) + "\n"

    channels = ("energy", "forces", "stress")
    if weights is None:
        weights = dict.fromkeys(channels, 1.)
    if set(weights).difference(channels) or any(
        not 0 < w < np.inf for w in weights.values()
    ):
        raise ValueError("Use positive finite weights for energy, forces or stress")
    blocks, energies = {}, []
    with TemporaryDirectory() as temp:
        basis = []
        for j, amplitudes in enumerate(np.eye(2)):
            path = Path(temp) / f"basis{j}.{family}"
            path.write_text(render(amplitudes))
            basis.append(cls(path))
        for frame in frames:
            s = frame[0]
            preds = [dict(_observations((s, *model.compute(s)))) for model in basis]
            energies.append([v["energy"][0] for v in preds])
            for name, target in _observations(frame):
                if name in weights:
                    block = np.column_stack((preds[0][name], preds[1][name], target))
                    blocks.setdefault(name, []).append(block)
    weights = dict(weights)
    units = dict(energy="eV", forces="eV/Å", stress="eV/Å³")
    for prop in properties:
        key = prop["name"]
        stencil = np.asarray(prop["stencil"], float)
        if (key in units or not energies or not prop["unit"]
                or stencil.shape != (len(energies),) or not np.isfinite(stencil).all()
                or not np.isfinite(prop["target"]) or not 0 < prop["weight"] < np.inf):
            raise ValueError("Invalid property name, weight, unit, target or stencil")
        blocks[key] = [np.r_[stencil @ energies, prop["target"]][None, :]]
        weights[key], units[key] = prop["weight"], prop["unit"]
    if not blocks:
        raise ValueError("No observed training targets")
    rows = {k: np.vstack(v) for k, v in blocks.items()}
    matrix = np.vstack([v*np.sqrt(weights[k]/len(v)) for k, v in rows.items()])
    coef, _, rank, sv = np.linalg.lstsq(matrix[:, :2], matrix[:, 2], rcond=None)
    if rank != 2 or np.min(coef) <= 0:
        raise ValueError("No identifiable positive amplitudes for these labels")
    return dict(
        family=family, parameters=dict(zip(names, coef.tolist())), table=render(coef),
        units={k: units[k] for k in rows}, weights={k: weights[k] for k in rows},
        gradient={k: (2*weights[k]*v[:, :2].T @ (v[:, :2] @ coef-v[:, 2])
                      / len(v)).tolist() for k, v in rows.items()},
        condition_number=float(sv[0]/sv[-1]),
        rmse={k: float(np.mean((v[:, :2] @ coef-v[:, 2])**2)**.5)
              for k, v in rows.items()},
    )


def evaluate(model, frames):
    """Report component RMSE against only the observed targets."""
    errors = {}
    for frame in frames:
        s = frame[0]
        pred = dict(_observations((s, *model.compute(s))))
        for name, target in _observations(frame):
            errors.setdefault(name, []).append(pred[name]-target)
    return {name: float(np.sqrt(np.mean(np.concatenate(e)**2)))
            for name, e in errors.items()}


def deletion_influence(frames, groups, test, *, cutoff_a, scale_a, response):
    """Refit without each whole group. Positive scores mean its removal helps."""
    from canvas.potentials.factory import build_potential

    if (len(groups) != len(frames) or len(set(groups)) < 2
            or {geometry_key(s) for s, *_ in test} & {geometry_key(s) for s, *_ in frames}):
        raise ValueError("Supply training groups and a disjoint test set")

    def refit(data):
        params = fit_lj(data, cutoff_a=cutoff_a, scale_a=scale_a)["params"]
        return params, evaluate(build_potential(params), test)[response]

    params, original = refit(frames)
    impacts = []
    for g in dict.fromkeys(groups):
        subset = [i for i, group in enumerate(groups) if group != g]
        trial, error = refit([frames[i] for i in subset])
        impacts.append(dict(removed=g, retained=subset, params=trial,
                            rmse=error, improvement=original-error))
    from canvas.workflow.artifacts import digest

    def label_digest(data):
        records = []
        for row in data:
            structure = row[0]
            records.append(dict(geometry=geometry_key(structure).hex(),
                                elements=list(structure.elements),
                                coords=structure.frac_coords,
                                observations=dict(_observations(row))))
        return digest(records)

    # The two-coefficient linear least-squares fit draws no random numbers.
    return dict(params=params, rmse=original, response=response,
                provenance=dict(train_sha256=label_digest(frames),
                                holdout_sha256=label_digest(test),
                                group_sha256=digest(list(groups)),
                                model_sha256=digest(params), random_seed=None,
                                solver="deterministic_linear_least_squares"),
                impacts=sorted(impacts, key=lambda d: -d["improvement"]))
