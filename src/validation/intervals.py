"""Member-wise nonlinear decisions and independent simultaneous error bands."""

import math

import numpy as np

from canvas.io.json_files import digest_file, read_json

from .extended_archive import activation, archived


def _diagnose(name, x, axes):
    """Fractions describe committee votes, not frequentist probabilities."""
    if name == "phonon":
        return dict(imaginary_fraction=(x < 0).mean(0))
    if name == "elastic":
        if (
            x.ndim != 3
            or x.shape[1] != x.shape[2]
            or x.shape[1] not in (3, 6)
            or not np.allclose(x, x.swapaxes(-1, -2), atol=1e-8, rtol=0)
        ):
            raise ValueError("Use symmetric in-plane or bulk Voigt stiffness matrices")
        softest = np.linalg.eigvalsh(x)[:, 0]
        return dict(
            softest=softest, positive_definite_fraction=float(np.mean(softest > 0))
        )
    if name in ("phase", "barrier"):
        # Explicit alternatives distinguish parallel paths from two directions.
        labels = axes.get("alternatives")
        if labels is None:
            return {}
        if (
            x.ndim != 2
            or not isinstance(labels, list)
            or len(labels) != x.shape[1]
            or not all(isinstance(k, str) and k for k in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError(
                "Require one ordered unique label per competing alternative"
            )
        winners = x == x.min(1, keepdims=True)
        return dict(
            lowest_fraction=(winners / winners.sum(1, keepdims=True)).mean(0),
            relative_to_first=x - x[:, :1],
        )
    return {}


def _calibrate(path, result, level):
    """One max-norm score per independent source for each complete observable.

    Split conformal rank ceil((n+1)*level) uses no interpolation. The axis-wise
    envelope is simultaneous within one property, conditional on exchangeability.
    """
    doc = read_json(path)
    if (
        doc["member_ids"] != result["member_ids"]
        or not doc["records"]
        or not isinstance(doc.get("training_sources"), list)
    ):
        raise ValueError(
            "Declare matching member order, training sources and calibration"
        )
    if not all(isinstance(src, str) and src.strip() for src in doc["training_sources"]):
        raise ValueError("Invalid training source")
    seen = set(result["sources"]) | set(doc["training_sources"])
    scores = {}
    for record in doc["records"]:
        src = record["source"]
        if not isinstance(src, str) or not src.strip() or src in seen:
            raise ValueError("Calibration source reused or missing")
        seen.add(src)
        for name, item in record["properties"].items():
            if name not in result["properties"]:
                raise ValueError("Unknown calibration property")
            obs = result["properties"][name]
            y = np.asarray(item["reference"], float)
            predictions = np.asarray(item["predictions"], float)
            if (
                item["unit"] != obs["unit"]
                or item["axes"] != obs["axes"]
                or predictions.shape != obs["values"].shape
                or y.shape != predictions.shape[1:]
                or not np.isfinite(y).all()
                or not np.isfinite(predictions).all()
            ):
                raise ValueError("Unmatched calibration shape, units, axes or values")
            scores.setdefault(name, []).append(
                float(np.max(abs(y - predictions.mean(0))))
            )
    for name, obs in result["properties"].items():
        errors = sorted(scores.get(name, []))
        rank = math.ceil((len(errors) + 1) * level)
        cal = dict(count=len(errors), rank=rank, status="insufficient_sources")
        if rank <= len(errors):
            radius = errors[rank - 1]
            cal.update(
                radius=radius,
                status="estimated",
                lower=obs["mean"] - radius,
                upper=obs["mean"] + radius,
            )
        obs["calibration"] = cal
    result["calibration_sha256"] = digest_file(path)


def intervals(settings):
    """Keep empirical spread, signed biases, fit error and sampling SE separate."""
    if set(settings) != {"members_file", "bands"}:
        raise ValueError("Use bands with members_file only")
    return reduce_bands(archived(settings["members_file"]), settings["bands"])


def reduce_bands(result, cfg):
    """Apply identical statistical conventions to live and archived predictions."""
    if not isinstance(cfg, dict) or cfg.keys() - {
        "level",
        "activation",
        "derived",
        "calibration_file",
        "errors",
    }:
        raise ValueError("Invalid interval settings")
    level = cfg.get("level", 0.95)
    if (
        type(level) not in (int, float)
        or not 0 < level < 1
        or type(cfg.get("activation", False)) != bool
    ):
        raise ValueError("Require level in (0,1) and boolean activation")
    if "derived" in cfg:
        _derived(result, cfg["derived"])
    if cfg.get("activation"):
        activation(result)
    errors = cfg.get("errors", {})
    if not isinstance(errors, dict) or errors.keys() - result["properties"].keys():
        raise ValueError("Unknown property error budget")
    for name, obs in result["properties"].items():
        x = np.asarray(obs["values"], float)
        tail = (1 - level) / 2
        obs["member_quantiles"] = np.quantile(x, [tail, 1 - tail], axis=0)
        if name == "elastic" and x.shape[1:] == (1, 1):
            obs["positive_definite_fraction"] = float(np.mean(x[:, 0, 0] > 0))
        else:
            obs.update(_diagnose(name, x, obs["axes"]))
        if not isinstance(errors.get(name, {}), dict):
            raise ValueError("Expected named error components")
        for key, raw in errors.get(name, {}).items():
            if obs.get(key) is not None:
                raise ValueError("Duplicate error component " + key)
            a = np.asarray(raw, float)
            if (
                key
                not in {
                    "reference_se",
                    "fit_se",
                    "size_shift",
                    "numerical_error",
                    "sampling_se",
                }
                or a.shape != x.shape[1:]
                or not np.isfinite(a).all()
                or (key != "size_shift" and np.any(a < 0))
            ):
                raise ValueError("Invalid component, shape or sign for " + name)
            obs[key] = a
    result.update(
        level=level, scope="member quantiles are descriptive, errors kept separate"
    )
    if "calibration_file" in cfg:
        _calibrate(cfg["calibration_file"], result, level)
    return result


def _derived(result, requested):
    """Evaluate inverse, exponential and eigenvalues before averaging."""
    from canvas.constants import KB_EV_PER_KELVIN
    from .propagation import _spread

    props = result["properties"]
    if (
        not isinstance(requested, dict)
        or not requested
        or requested.keys()
        - {
            "lifetime",
            "compliance",
            "barrier_rate",
            "diffusion_principal",
        }
    ):
        raise ValueError("Unknown interval derivation")
    for key, cfg in requested.items():
        name = dict(
            lifetime="scattering_rate",
            compliance="elastic",
            barrier_rate="barrier",
            diffusion_principal="diffusion_tensor",
        )[key]
        if (
            name not in props
            or key in props
            or (key != "barrier_rate" and cfg is not True)
        ):
            raise ValueError(f"Require distinct derived {key} and input {name}")
        row = props[name]
        x = np.asarray(row["values"], float)
        axes = dict(row["axes"])
        if key == "lifetime":
            # Input is inverse lifetime in s^-1, not a linewidth in THz.
            if np.any(x <= 0) or row["unit"] != "s^-1":
                raise ValueError("Require positive inverse lifetimes in s^-1")
            values, unit = 1e12 / x, "ps"
        elif key == "barrier_rate":
            if not isinstance(cfg, dict) or set(cfg) != {"temperature_k", "attempt_hz"}:
                raise ValueError("Provide Arrhenius temperature and attempt frequency")
            if any(
                type(v) not in (float, int) or not 0 < v < np.inf for v in cfg.values()
            ):
                raise ValueError("Require finite positive temperature and prefactor")
            if np.any(x < 0) or row["unit"] != "eV" or "temperature_k" in axes:
                raise ValueError("Use nonnegative static barriers in eV")
            values = cfg["attempt_hz"] * np.exp(
                -x / (KB_EV_PER_KELVIN * cfg["temperature_k"])
            )
            unit = "s^-1"
            axes.update(cfg)
        elif key == "compliance":
            if (
                x.ndim != 3
                or x.shape[1] != x.shape[2]
                or not np.allclose(x, x.swapaxes(1, 2), rtol=0, atol=1e-8)
                or np.any(np.linalg.eigvalsh(x) <= 0)
            ):
                raise ValueError("Compliance requires positive definite stiffness")
            values, unit = np.linalg.inv(x), f"1/({row['unit']})"
        else:
            values, unit = np.linalg.eigvalsh(x), row["unit"]
            axes["principal_order"] = "ascending"
        props[key] = dict(
            _spread(values, result["member_ids"], unit, {}),
            axes=axes,
            derived_from=name,
        )
