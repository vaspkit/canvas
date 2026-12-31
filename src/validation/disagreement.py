"""Evaluate committee warnings on matched labels without additional inference."""

from collections import defaultdict

import numpy as np


def _decision(quantity, spread, error, limit, **context):
    """Use the same dimensional budget for dispersion and absolute error."""
    if not np.isfinite([spread, error, limit]).all() or limit <= 0:
        raise ValueError("Invalid committee dispersion, error or threshold")
    alert = bool(spread > limit)
    failed = bool(error > limit)
    return dict(
        quantity=quantity,
        population_spread=float(spread),
        absolute_error=float(error),
        limit=limit,
        outcome=("t" if alert == failed else "f") + ("p" if alert else "n"),
        **context,
    )


def frame_checks(sample, flags, result, spread, params, index):
    """Compare the same frames and units as EnsemblePotential.predict.

    Aggregate force vectors by maximum atomic norm. Stress uses the largest
    Cartesian component. Neither statistic is divided by the member count.
    """
    cell, e, f, s, has_energy = sample
    energy, force, stress = result
    if has_energy:
        yield _decision(
            "energy_eV_atom",
            spread["energy_std_eV_atom"],
            abs(energy - e) / len(cell),
            params["energy_tolerance"],
            frame=index,
        )
    if flags[0]:
        yield _decision(
            "force_eV_A",
            max(spread["force_std_eV_A"]),
            np.linalg.norm(force - f, axis=1).max(),
            params["force_tol"],
            frame=index,
        )
    if flags[1] and stress is not None:
        yield _decision(
            "stress_eV_A3",
            np.max(spread["stress_std_eV_A3"]),
            np.abs(stress - s).max(),
            params["stress_tolerance"],
            frame=index,
        )


def property_checks(material):
    """Propagate through member properties before taking the population SD.

    Only compare complete matched records. Coordinates distinguish points
    along a path. Absolute model energy zeros cannot be pooled.
    """
    models = list(material["models"])
    if len(models) < 2:
        return []
    groups = defaultdict(list)
    for row in material["comparisons"]:
        key = row["key"]
        if key.endswith(("_THz", "_GPa")) or key == "migration_eV":
            signature = tuple(
                row.get(k)
                for k in (
                    "key",
                    "source",
                    "condition",
                    "coordinate",
                    "reference",
                    "tolerance",
                )
            )
            groups[signature].append(row)
    checks = []
    for signature, rows in groups.items():
        key, source, condition, coordinate, ref, limit = signature
        if [r["model"] for r in rows] != models or any(
            r["observed"] is None for r in rows
        ):
            continue
        values = [row["observed"] for row in rows]
        checks.append(
            _decision(
                key,
                np.std(values),
                abs(np.mean(values) - ref),
                limit,
                reference=ref,
                source=source,
                coordinate=coordinate,
                condition=condition,
                predictions=dict(zip(models, values)),
                numerical_error=None,
                sampling_error=None,
            )
        )
    return checks


def summarize(checks):
    """Keep both false alarms and low-spread misses, including common bias."""
    counts = defaultdict(lambda: dict(tp=0, fp=0, fn=0, tn=0))
    for check in checks:
        counts[check["quantity"]][check["outcome"]] += 1
    return dict(
        confusion=dict(counts),
        observations=checks,
        scope="Empirical dispersion only. Missing uncertainty terms are unknown.",
    )
