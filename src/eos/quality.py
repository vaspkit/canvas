"""Review stored energy-volume observations without invoking a potential."""

import numpy as np
from scipy.optimize import curve_fit

from canvas.eos.models import (
    EOS_REGISTRY,
    _fit_bm4_polynomial,
    get_eos_bounds,
    get_eos_initial_guess,
)
from canvas.eos.result import EOSResult
from canvas.io.quality_evidence import finite, missing, sensitivity


def _trimmed_fit(model, v, e):
    """Fit the same EOS after omitting both endpoints, retaining native units."""
    meta = EOS_REGISTRY[model]
    bounds = get_eos_bounds(v, e, model)
    if model == "bm4":
        fit = _fit_bm4_polynomial(v, e, bounds)
    else:
        # Match the gradient tolerance to the step and residual tolerances.
        # Otherwise exact model data can acquire a spurious volume shift
        # in the endpoint-trimmed window from early gradient termination.
        options = {"jac": "cs"} if model == "bm3" else {}
        fit, _ = curve_fit(
            meta["energy"],
            v,
            e,
            p0=get_eos_initial_guess(v, e, model),
            bounds=bounds,
            maxfev=20000,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            **options,
        )
    if np.ptp(e) == 0:
        raise ValueError("Constant energy does not define an equilibrium volume.")
    return dict(zip(meta["param_names"], finite(fit)))


def evaluate(task, f, params):
    """Inspect stable pressure branches and quantify fit sensitivity."""
    out = {
        k: missing(reason)
        for k, reason in (
            ("pressure_branch", "Need a complete fitted EOS and requested pressures."),
            ("volume_window", "Need an overdetermined inner fit."),
            ("model_spread", "Need two comparable equilibrium fits."),
        )
    }
    if f.get("raw_volumes") is None:
        return out
    v = finite(f["raw_volumes"])
    if v.ndim != 1 or np.any(v <= 0) or np.unique(v).size != v.size:
        raise ValueError("Require distinct positive volumes.")
    table = f.get("all_models_summary") or {}
    estimates = [
        row["v0"]
        for row in table.values()
        if row.get("v0") is not None
        and row.get("b0", 0) > 0
        and v.min() < row["v0"] < v.max()
    ]
    if len(estimates) > 1:
        out["model_spread"] = sensitivity(
            np.ptp(finite(estimates)),
            f.get("volume_limit_ang3"),
            unit="Angstrom^3",
            models=len(estimates),
        )
    model = f.get("model_name")
    if model not in EOS_REGISTRY:
        return out
    names = EOS_REGISTRY[model]["param_names"]
    if f.get("raw_energies") is not None:
        energy = finite(f["raw_energies"])
        if energy.shape != v.shape:
            raise ValueError("Energy and volume grids differ.")
        if len(v) - 2 > len(names) and "V0" in names and "v0_ang3" in f:
            order = np.argsort(v)[1:-1]
            try:
                inner = _trimmed_fit(model, v[order], energy[order])
                row = sensitivity(
                    inner["V0"] - f["v0_ang3"],
                    f.get("volume_limit_ang3"),
                    unit="Angstrom^3",
                    inner_bulk_gpa=float(inner["B0"]),
                )
                if not v[order[0]] < inner["V0"] < v[order[-1]] or inner["B0"] <= 0:
                    row.update(status="FAIL", reason="Invalid inner minimum.")
                out["volume_window"] = row
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                out["volume_window"] = dict(status="WARNING", reason=str(exc))
    if (
        f.get("pressure_eval_gpa") is not None
        and np.size(f["pressure_eval_gpa"])
        and all(k in f for k in ("fitted_params", "bp", "e0_ev", "b0_gpa", "v0_ang3"))
    ):
        obj = EOSResult(
            model,
            f["e0_ev"],
            f["v0_ang3"],
            f["b0_gpa"],
            f["bp"],
            v,
            f.get("raw_energies", []),
            f.get("rmse_ev", 0),
            f.get("r_squared", 0),
            f["fitted_params"],
            table,
            f.get("bpp_gpa_inv"),
        )
        rows = []
        for pressure in finite(f["pressure_eval_gpa"]):
            try:
                volume, bulk, _ = obj._invert_pressure_state(float(pressure))
                scope = (
                    "interpolation" if v.min() <= volume <= v.max() else "extrapolation"
                )
                rows.append(
                    dict(
                        pressure_gpa=float(pressure),
                        volume_ang3=float(volume),
                        bulk_gpa=float(bulk),
                        scope=scope,
                    )
                )
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                rows.append(
                    dict(
                        pressure_gpa=float(pressure),
                        scope="unavailable",
                        reason=str(exc),
                    )
                )
        status = (
            "PASS" if all(r["scope"] == "interpolation" for r in rows) else "WARNING"
        )
        out["pressure_branch"] = dict(status=status, states=rows)
    return out
