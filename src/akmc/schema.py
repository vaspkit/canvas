"""Shared controls for fixed-cell adaptive kinetic Monte Carlo."""

import math
from pathlib import Path

from canvas.core.execution import validate_execution_support
from canvas.potentials.derivatives import derivative_spec, requested_method
from canvas.io.schema import ParamSpec

TASK_NAME = "akmc"
TASK_DESCRIPTION = "Off-lattice adaptive kinetic Monte Carlo with Dimer searches"
TASK_ALIASES = ()

AKMC_SPECS = [
    derivative_spec(TASK_NAME),
] + [
    ParamSpec(
        name, value, float if value is None else type(value), section="AKMC",
        is_path=name == "output_dir", description=description,
        choices=["constant", "vineyard"] if name == "prefactor_mode" else None,
    )
    for name, value, description in [
        ("temperature_k", 600.0, "Temperature for activated rates (K)."),
        ("kmc_steps", 10, "Maximum number of committed transitions."),
        ("max_time_s", None, "Optional physical time limit (s)."),
        ("random_seed", 42, "Nonnegative seed for searches and event sampling."),
        ("select_atoms", "all", "Mobile atoms, one-based indices or species."),
        ("initial_displacement", 0.1, "Initial search perturbation (Å)."),
        ("dimer_separation", 0.001, "Dimer half-separation (Å)."),
        ("downhill_step", 0.05, "Step along either unstable direction (Å)."),
        ("force_tol", 1e-4, "Force threshold (eV/Å)."),
        ("rotation_tol", 1e-4, "Dimer rotation tolerance (eV/Å²)."),
        ("max_step", 0.05, "Maximum translation per iteration (Å)."),
        ("max_iters", 500, "Iterations per local optimization."),
        ("position_tol", 0.01, "State and saddle matching tolerance (Å)."),
        ("energy_tol", 1e-5, "Total energy matching tolerance (eV)."),
        ("curvature_tol", 1e-5, "Hessian mode tolerance (eV/Å²)."),
        ("min_searches", 12, "Minimum verified hits per state."),
        ("repeat_window", 8, "Required consecutive rediscoveries."),
        ("max_searches", 80, "Total attempts per state including failures."),
        ("max_barrier_ev", None, "Optional upper barrier in either direction (eV)."),
        ("search_confidence", None, "Optional repeat-score threshold, 0 < C < 1."),
        ("verify_connectivity", False, "Verify both downhill signs at two offsets."),
        ("branch_angle_deg", None, "Probe both transverse tilts, 0 < angle < 90°."),
        ("periodic_seeds", False, "Try half-cell saddle seeds on periodic axes."),
        ("prefactor_mode", "constant", "Constant or harmonic Vineyard prefactor."),
        ("attempt_frequency", 1e13, "Constant-mode attempt frequency (Hz)."),
        ("single_vacancy", False, "Infer vacancy motion from net atomic motion."),
        ("lags_s", [], "Increasing positive transport lags (s), empty for auto."),
        ("auto_plot", False, "Export separate diagnostic figures."),
        ("output_dir", ".", "Directory for catalog, trajectory and checkpoint."),
        ("output_prefix", "akmc", "File prefix inside output_dir."),
        ("checkpoint_file", "checkpoint.json", "Restart file under output_dir."),
        ("resume_calc", False, "Continue from a matching checkpoint."),
    ]
]


def _positive(value, name):
    """Reject invalid scalars before constructing the potential."""
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def resolve_akmc_params(params=None):
    """Validate flat task settings without truncating counts or changing units."""
    params = params or {}
    values = validate_execution_support(params, task=TASK_NAME)
    for spec in AKMC_SPECS:
        key = spec.name
        value = params.get(key, spec.default)
        if spec.type is float:
            if value is not None or spec.default is not None:
                value = _positive(value, key)
                if key == "branch_angle_deg" and value >= 90.:
                    raise ValueError("branch_angle_deg must be strictly below 90")
                if key == "search_confidence" and value >= 1.:
                    raise ValueError("search_confidence must be strictly below 1")
        elif spec.type is int:
            minimum = 0 if key == "random_seed" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        elif spec.type is bool:
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif key == "lags_s":
            if not isinstance(value, (list, tuple)):
                raise ValueError("lags_s must be an array of times in seconds")
            value = [_positive(lag, key) for lag in value]
            if value and (len(value) < 3 or value != sorted(set(value))):
                raise ValueError("lags_s requires at least three increasing times")
        else:
            if key in ("output_dir", "checkpoint_file") and isinstance(value, Path):
                value = str(value)
            if key == "select_atoms" and type(value) is int and value > 0:
                value = str(value)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
            value = value.strip()
            if spec.choices:
                value = value.lower()
                if value not in spec.choices:
                    raise ValueError(f"{key} must be one of {spec.choices}")
            if key == "output_prefix" and (
                Path(value).name != value or value in (".", "..")
            ):
                raise ValueError("output_prefix must be a filename in output_dir")
        values[key] = value

    if values["branch_angle_deg"] is not None:
        values["verify_connectivity"] = True
    required = max(values["min_searches"], values["repeat_window"] + 1)
    if values["max_searches"] < required:
        raise ValueError(f"max_searches must be at least {required}")
    values["derivative_method"] = requested_method(values)
    return values
