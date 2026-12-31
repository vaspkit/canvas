"""In-memory, shifted Lennard-Jones fits on ordered, labelled structures.

Coordinates are fractional in row-vector cells (angstrom). Each optional
target is a total energy in eV, an (N, 3) array in eV/angstrom or a
tension-positive (3, 3) stress in eV/angstrom^3. No model paths, executable
callbacks or request-selected calculator classes are used.
"""

from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
from canvas.train.pair_fit import ResidualModel, evaluate, fit_lj, residual_labels
from canvas.train.transfer import (
    _disjoint,
    distill_lj,
    projected_fit,
    two_level_fit,
)

from .review import _cell


def _frame(structure, energy_ev=None, forces_ev_a=None, stress_ev_a3=None):
    """Preserve missing observations and reject an unlabelled training row."""
    if energy_ev is None and forces_ev_a is None and stress_ev_a3 is None:
        raise ValueError("A labelled frame requires at least one observation")
    cell = _cell(**structure)
    if stress_ev_a3 is not None and not any(cell.pbc):
        raise ValueError("A stress target requires a periodic cell")
    return cell, energy_ev, forces_ev_a, stress_ev_a3


def _rows(records):
    return [_frame(**r) for r in records]


def _model(epsilon_ev, sigma_a, cutoff_a):
    """Admit exactly three numerical LJ parameters."""
    if any(type(v) not in (int, float) for v in (epsilon_ev, sigma_a, cutoff_a)):
        raise ValueError("Use numerical LJ energy and length parameters")
    return LennardJonesPotential(epsilon_ev, sigma_a, cutoff_a)


def _fitted_model(fit):
    p = fit["params"]
    return _model(p["lj_epsilon"], p["lj_sigma"], p["lj_cutoff"])


def fit_lj_residual(train, test, *, baseline, reference_ev, cutoff_a, scale_a):
    """Fit high minus baseline minus atomic offsets, then restore the full model.

    Supply the frozen LJ baseline and a high-minus-low eV offset per element.
    Report training loss for the residual and held-out error for the sum.
    """
    rows, holdout = _rows(train), _rows(test)
    _disjoint(rows, holdout)
    base = _model(**baseline)
    delta = residual_labels(rows, base, reference_ev)
    fit = fit_lj(delta, cutoff_a=cutoff_a, scale_a=scale_a)
    restored = ResidualModel(base, _fitted_model(fit), reference_ev)
    return dict(fit=fit, reference_ev=reference_ev, baseline=baseline,
                restored_rmse=evaluate(restored, holdout))


def fit_lj_parameters(train, test, *, cutoff_a, scale_a, weights=None, properties=()):
    """Fit positive LJ amplitudes and score separate labelled holdout structures."""
    rows, holdout = _rows(train), _rows(test)
    _disjoint(rows, holdout)
    fit = fit_lj(rows, cutoff_a=cutoff_a, scale_a=scale_a, weights=weights,
                 properties=properties)
    return dict(fit=fit, holdout_rmse=evaluate(_fitted_model(fit), holdout))


def fit_lj_levels(low, high, low_test, high_test, *, reference_ev, cutoff_a,
                  scale_a, level_settings):
    """Compare a two-level residual fit with a high-only fit on identical tests."""
    return two_level_fit(
        _rows(low), _rows(high), _rows(low_test), _rows(high_test),
        reference_ev=reference_ev, cutoff_a=cutoff_a, scale_a=scale_a,
        level_settings=level_settings,
    )


def distill_lj_pair(structures, test, *, baseline, correction, reference_ev,
                    cutoff_a, scale_a):
    """Distill two LJ terms into one, separating teacher error from test error.

    Each teacher term takes epsilon_ev, sigma_a and cutoff_a. Unlabelled
    training geometries are scored by the teacher. Separate test frames
    must carry independent labels in the declared energy convention.
    """
    teacher = ResidualModel(_model(**baseline), _model(**correction), reference_ev)
    return distill_lj(teacher, [_cell(**s) for s in structures], _rows(test),
                      cutoff_a=cutoff_a, scale_a=scale_a)


def _state(atomistic, coarse, pressure_ev_a3, temperature_k):
    """Keep the atomistic and coarse time histories separate for each state."""
    return dict(atomistic=_rows(atomistic), coarse=[_cell(**s) for s in coarse],
                pressure_ev_a3=pressure_ev_a3, temperature_k=temperature_k)


def fit_lj_beads(train, tests, groups, species, *, cutoff_a, scale_a):
    """Fit compact bead forces and compare distributions at labelled states.

    Use zero-based atom groups. Pressure and temperature histories are
    pairs of atomistic and coarse arrays. No time rescaling is inferred.
    """
    states = {name: _state(**data) for name, data in tests.items()}
    return projected_fit(_rows(train), states, groups, species,
                         cutoff_a=cutoff_a, scale_a=scale_a)


TOOLS = {fn.__name__: fn for fn in (
    fit_lj_residual, fit_lj_parameters, fit_lj_levels, distill_lj_pair, fit_lj_beads,
)}
