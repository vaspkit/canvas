"""Registered, same-input reference reductions for analysis archives."""

import numpy as np
from scipy.stats import linregress

from .checks import CHECKS
from .reductions import REFERENCES as MATERIAL_REFERENCES


def _viscosity(p):
    rate = np.array([linregress(p["depth_a"], row).slope*1e10
                     for row in p["flow_m_s"]])
    return np.asarray(p["stress_xy_gpa"])*1e9/rate


def _collective(p):
    # Independent expansion of |Σ dr|² as a trace over every i,j pair.
    x = np.asarray(p["unwrapped_a"], float)
    out = []
    for lag in p["lags"]:
        d = x[lag:]-x[:-lag]
        out.append(np.einsum("tia,tja->", d, d)/(len(d)*x.shape[1]))
    return out


def _jump(p):
    z = np.array(p["depth_a"])-p["interface_a"]
    temp = np.mean(p["temperature_k"], axis=0)
    out = []
    for a, b, c, d in p["windows_a"]:
        intercepts = []
        for lo, hi in ((a, b), (c, d)):
            use = (lo <= np.array(p["depth_a"])) & (np.array(p["depth_a"]) <= hi)
            intercepts.append(linregress(z[use], temp[use]).intercept)
        out.append(intercepts[0]-intercepts[1])
    return out


# Each entry defines the comparison quantity independently of file layout.
REFERENCES = {
    **CHECKS,
    **MATERIAL_REFERENCES,
    "shear_response": ("viscosity_pa_s", "Pa s", "scipy.stats.linregress",
                       "eta = sigma_xy / (dv_x/dy)", _viscosity,
                       lambda r: r["viscosity_pa_s"]),
    "cooperative_hops": ("collective_a2", "angstrom^2", "all-pair expansion",
                         "sum_ij <dr_i . dr_j> / N", _collective,
                         lambda r: [m["collective_a2"] for m in r["moments"]]),
    "interface_windows": ("jump_k", "K", "scipy.stats.linregress",
                          "T_hot(0) - T_cold(0)", _jump,
                          lambda r: [m["jumps_k"][0] for m in r["fits"]]),
}


def check_tolerances(atol, rtol):
    """Require finite nonnegative scalar bounds in observable units and relative."""
    for value in (atol, rtol):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value)) or value < 0):
            raise ValueError("Require nonnegative finite tolerances")


def compare_result(tool, payload, raw, atol, rtol):
    """Check one fresh or archived observable without invoking the solver."""
    check_tolerances(atol, rtol)
    if tool in CHECKS:
        name, unit, source, formula, compare, kind, exact = REFERENCES[tool]
        if callable(unit):
            unit = unit(payload)
        if tool in ("curvature_response", "compare_physical_records"):
            if raw["unit"] != unit:
                raise ValueError("Stored unit differs from the comparison unit")
        if tool == "optical_derivative" and raw["units"] != unit:
            raise ValueError("Stored optical derivative unit mismatch")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            actual, expected = compare(payload, raw)
    else:
        name, unit, source, formula, reference, extract = REFERENCES[tool]
        kind, exact = "same_input_independent_reduction", False
        if unit is None:
            unit = payload["clamped_path"]["unit"]
        if tool in ("internal_relaxation", "conductivity_decomposition"):
            if raw["unit"] != unit:
                raise ValueError("Stored unit differs from the comparison unit")
        actual, expected = extract(raw), reference(payload)
    expected, actual = np.asarray(expected), np.asarray(actual)
    if (actual.dtype.kind not in "iuf" or expected.dtype.kind not in "iuf"
            or actual.shape != expected.shape
            or not actual.size or not np.isfinite([actual, expected]).all()):
        raise ValueError("Comparison needs finite arrays of identical shape")
    if exact and (expected.dtype.kind not in "iu" or actual.dtype.kind not in "iu"):
        raise ValueError("Discrete comparisons require integers")
    # Convert before subtraction to avoid unsigned wraparound on array inputs.
    delta = abs(actual.astype(float) - expected.astype(float))
    magnitude = abs(expected.astype(float))
    use = magnitude > atol
    within = actual == expected if exact else delta <= atol + rtol * magnitude
    worst = int(delta.argmax())
    errors = dict(
        max_absolute=float(delta.max()), worst=worst,
        outside_count=int(np.count_nonzero(~within)),
        worst_index=list(map(int, np.unravel_index(worst, delta.shape))),
        effective_relative=float((delta[use] / magnitude[use]).max())
        if use.any() else None, atol=atol, rtol=rtol,
    )
    return dict(
        passed=bool(within.all()),
        source=source, observable=name, unit=unit, formula=formula,
        actual=actual, reference=expected, errors=errors,
        evidence_type=kind,
    )


def cross_verify(tool, payload, atol, rtol):
    """Run an analysis and check its named observable at the declared evidence level."""
    from canvas.analysis_tools import analyze
    from canvas.database.campaign import research_report

    if tool not in REFERENCES:
        raise ValueError(f"No independent reference for {tool!r}")
    check_tolerances(atol, rtol)
    raw = analyze(tool, payload)["result"]
    check = compare_result(tool, payload, raw, atol, rtol)
    limit = ("Only the named observable is checked. Result identities and "
             "contracts do not provide independent solver validation.")
    report = research_report([dict(
        task=tool, observable=check["observable"], value=check["actual"].tolist(),
        unit=check["unit"], formula=check.pop("formula"),
        conditions=dict(reference=check["source"], passed=check["passed"],
                        evidence_type=check["evidence_type"]),
        error=check["errors"], limitations=limit,
        evidence="result.actual and result.reference",
    )])
    return dict(check, markdown=report["markdown"])
