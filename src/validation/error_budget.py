"""Audit property errors on paired independent calibration and test sources."""

from collections import defaultdict
from math import ceil

import numpy as np

from canvas.io.json_files import digest_file, read_json
from canvas.soec.sampling import effective_samples

from .model_statistics import holdout_risk


def _components(row):
    """Report signed contrasts in native units, not independent variances."""
    result = {}
    for name in ("label", "numerical", "size"):
        pair = row.get(name)
        if pair is not None:
            x = np.asarray(pair, float)
            if x.shape != (2,) or not np.isfinite(x).all():
                raise ValueError(f"Supply a baseline and an alternative for {name}")
            result[name + "_shift"] = x[1] - x[0]
    if "series" in row:
        x = np.asarray(row["series"], float)
        if x.ndim != 1 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a finite sampling series")
        n = effective_samples(x[:, None]) if len(x) >= 4 else None
        # g = 1 + 2 sum rho(t). The integrated time is g/2 in samples.
        result["sampling"] = dict(
            count=len(x),
            effective=n,
            tau_int=len(x) / (2 * n) if n else None,
            mean_se=x.std(ddof=1) / np.sqrt(n) if n and n >= 2 else None,
            status="estimated" if n and n >= 2 else "insufficient_sampling",
        )
    return result


def _bias(errors, rng, draws):
    """Bootstrap independent sources and jackknife the signed mean error."""
    n = len(errors)
    if n < 2:
        return dict(status="insufficient_sources")
    # Resample whole observations, never individual committee members.
    boot = [rng.choice(errors, n).mean() for _ in range(draws)]
    deleted = (errors.sum() - errors) / (n - 1)
    se = np.sqrt((n - 1) / n * np.sum((deleted - deleted.mean()) ** 2))
    return dict(bootstrap_95=np.quantile(boot, [0.025, 0.975]), jackknife_se=se)


def _correlation(matrix):
    """Effective dimension of the member residual correlation matrix."""
    if len(matrix) < 2 or np.any(np.ptp(matrix, axis=0) == 0):
        return dict(status="undefined_correlation")
    corr = np.corrcoef(matrix.T)
    return dict(correlation=corr, effective_rank=len(corr) ** 2 / np.sum(corr**2))


def _coverage(calibration, test, levels):
    """Split-conformal radii for exchangeable absolute residuals in one stratum."""
    curve = []
    errors = np.sort(np.abs(calibration))
    for level in levels:
        k = ceil((len(errors) + 1) * level)
        radius = errors[k - 1] if k <= len(errors) else None
        curve.append(
            dict(
                level=level,
                radius=radius,
                empirical=(
                    np.mean(np.abs(test) <= radius) if radius is not None else None
                ),
            )
        )
    return curve


def _audit(data, settings):
    """Preserve source pairing for covariance across unlike property units."""
    draws = settings.get("draws", 1000)
    seed = settings.get("seed", 0)
    levels = settings.get("levels", [0.5, 0.8, 0.95])
    axes = settings.get("group_by", ["material", "phase"])
    if (
        settings.keys() - {"draws", "seed", "levels", "group_by"}
        or type(seed) is not int
        or seed < 0
        or type(draws) is not int
        or draws < 2
        or not isinstance(levels, list)
        or not levels
        or any(type(x) not in (int, float) or not 0 < x < 1 for x in levels)
        or not isinstance(axes, list)
        or not axes
        or len(set(axes)) != len(axes)
        or set(axes) - {"material", "phase", "element", "temperature_k", "pressure_gpa"}
    ):
        raise ValueError("Invalid group_by, draws, seed or coverage levels")
    rng = np.random.default_rng(seed)
    specs = data["properties"]
    if not specs or not data["records"]:
        raise ValueError("Supply properties and independent source records")
    for name, spec in specs.items():
        if (
            not isinstance(spec, dict)
            or set(spec) - {"unit", "spread_limit", "error_limit", "interval_factor"}
            or not {"unit", "spread_limit", "error_limit"} <= spec.keys()
            or any(
                type(x) not in (int, float) or not 0 < x < np.inf
                for k, x in spec.items()
                if k != "unit"
            )
        ):
            raise ValueError(f"Invalid error thresholds for {name}")
    roles = {}
    members = None
    paired = defaultdict(dict)
    strata = defaultdict(list)
    metadata = {}
    for row in data["records"]:
        if row.keys() - {
            "source",
            "role",
            "material",
            "phase",
            "element",
            "temperature_k",
            "pressure_gpa",
            "property",
            "unit",
            "predictions",
            "reference",
            "label",
            "numerical",
            "size",
            "series",
        }:
            raise ValueError("Unknown observation field")
        src, role, prop = row["source"], row["role"], row["property"]
        key = tuple(row.get(a) for a in axes)
        for axis, v in zip(axes, key):
            if axis in ("pressure_gpa", "temperature_k"):
                if type(v) not in (float, int) or axis == "temperature_k" and v < 0:
                    raise ValueError("Invalid temperature or pressure")
            elif not isinstance(v, str) or not v.strip():
                raise ValueError("Missing grouping label")
        context = {
            k: row.get(k)
            for k in ("material", "phase", "element", "temperature_k", "pressure_gpa")
        }
        if (
            role not in ("calibration", "test")
            or roles.setdefault(src, role) != role
            or metadata.setdefault(src, context) != context
            or prop not in specs
            or prop in paired[src]
            or src in data.get("training_sources", [])
            or row["unit"] != specs[prop]["unit"]
            or None in key
        ):
            raise ValueError("Source overlap, duplicate, group or unit mismatch")
        pred = row["predictions"]
        if (
            not isinstance(pred, dict)
            or not isinstance(src, str)
            or not src.strip()
            or any(
                type(v) not in (int, float) for v in [*pred.values(), row["reference"]]
            )
        ):
            raise ValueError("Expected a named source and scalar predictions")
        if members is None:
            members = sorted(pred)
        if sorted(pred) != members or len(members) < 2:
            raise ValueError("Every source must use the same committee")
        residual = np.array([pred[m] for m in members], float) - float(row["reference"])
        if residual.ndim != 1 or not np.isfinite(residual).all():
            raise ValueError("Expected finite scalar predictions")
        paired[src][prop] = residual
        strata[prop, key].append(row)
    if {r["property"] for r in data["records"]} != set(specs):
        raise ValueError("Missing property observations")
    groups = []
    for (prop, key), rows in sorted(strata.items(), key=lambda x: str(x[0])):
        test = [r for r in rows if r["role"] == "test"]
        cal = [
            paired[r["source"]][prop].mean() for r in rows if r["role"] == "calibration"
        ]
        item = dict(
            property=prop,
            group=dict(zip(axes, key)),
            calibration_count=len(cal),
            test_count=len(test),
            unit=specs[prop]["unit"],
        )
        groups.append(item)
        if not test:
            item.update(status="no_test")
            continue
        # Use a single group here. Strata have already been split above.
        risk = holdout_risk(
            [dict(r, material="group", phase="group") for r in test], [], **specs[prop]
        )["groups"][0]
        for field in ("material", "phase"):
            risk.pop(field)
        matrix = np.stack([paired[r["source"]][prop] for r in test])
        err = matrix.mean(1)
        if cal:
            # The signed drift is diagnostic. A distribution test needs two
            # disjoint exchangeable groups, never bootstrap copies of frames.
            from scipy.stats import ks_2samp

            item["bias_shift"] = err.mean() - np.mean(cal)
            if min(len(cal), len(err)) >= 2:
                test_shift = ks_2samp(err, cal)
                item["residual_ks"] = dict(
                    statistic=test_shift.statistic, p=test_shift.pvalue
                )
        item.update(
            risk,
            bias_interval=_bias(err, rng, draws),
            committee=_correlation(matrix),
            calibration_curve=_coverage(cal, err, levels),
            drift="unseen_group" if not cal else "represented",
            components=[_components(r) for r in test],
        )
    names = sorted(specs)
    aligned = [s for s in paired if roles[s] == "test" and len(paired[s]) == len(names)]
    if not any(v == "test" for v in roles.values()):
        raise ValueError("No independent test sources")
    cov = None
    if len(aligned) > 1:
        matrix = np.array([[paired[s][p].mean() for p in names] for s in aligned])
        cov = np.atleast_2d(np.cov(matrix.T, ddof=1))
    derived = {}
    for label, entry in data.get("contrasts", {}).items():
        coefficients = entry["coefficients"]
        if (
            not coefficients
            or coefficients.keys() - specs.keys()
            or any(type(v) not in (float, int) for v in coefficients.values())
            or any(specs[k]["unit"] != entry["unit"] for k in coefficients)
        ):
            raise ValueError("Use a linear contrast of matching property units")
        g = np.array([coefficients.get(p, 0.0) for p in names])
        # Var(g.T @ residual) includes cross terms. This describes spread
        # across sources, not the sampling variance of their mean.
        derived[label] = dict(
            unit=entry["unit"], variance=None if cov is None else g @ cov @ g
        )
    return dict(
        groups=groups,
        member_ids=members,
        draws=draws,
        seed=seed,
        contrasts=derived,
        paired_sources=aligned,
        properties=names,
        units=[specs[p]["unit"] for p in names],
        residual_covariance=cov,
    )


def run_budget(cell, potential, settings, folder):
    """Evaluate archived matched predictions without launching a calculator."""
    if "observations_file" not in settings:
        raise ValueError("Supply observations_file")
    path = settings.pop("observations_file")
    try:
        return dict(_audit(read_json(path), settings), input_sha256=digest_file(path))
    except KeyError as exc:
        raise ValueError(f"Missing uncertainty field {exc}") from exc
