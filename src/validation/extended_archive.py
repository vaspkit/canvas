"""Reduce matched member archives without rerunning MD or fitting over models."""

import numpy as np

from canvas.io.json_files import digest_file, read_json

from .propagation import _spread


_UNITS = {
    "diffusion": ("cm^2/s", "m^2/s"),
    "diffusion_tensor": ("cm^2/s", "m^2/s"),
    "activation_energy": ("eV",),
    "event_rate": ("s^-1",),
    "total_rate": ("s^-1",),
    "event_probability": ("1",),
    "heat_current_acf": ("eV^2 angstrom^2/fs^2",),
    "sheet_conductance": ("W/K",),
    "phonon": ("THz",),
    "elastic": ("GPa", "N/m", "nN"),
    "barrier": ("eV",),
    "defect": ("eV",),
    "eos": ("eV/atom",),
    "sigma_ne": ("S/m",),
    "sigma_charge": ("S/m",),
    "haven_ratio": ("1",),
    "hopping_rate": ("s^-1",),
    "qha_volume": ("angstrom^3/cell",),
    "qha_bulk": ("GPa",),
    "qha_cv": ("J/mol-cell/K",),
    "qha_cp": ("J/mol-cell/K",),
    "qha_alpha_v": ("1/K",),
    "qha_alpha_l": ("1/K",),
    "qha_b_s": ("GPa",),
    "free_energy": ("eV/cell",),
    "toec": ("GPa", "N/m", "nN"),
    "thermal_conductivity": ("W/m/K",),
    "lifetime": ("ps",),
    "scattering_rate": ("s^-1",),
    "group_velocity": ("m/s",),
    "gsfe": ("mJ/m^2",),
    "tensile": ("GPa", "N/m", "nN"),
    "surface": ("J/m^2",),
    "phase": ("eV/atom",),
}


def _temperature(axes, values):
    t = np.asarray(axes.get("temperature_k"))
    if (t.ndim != 1 or not t.size or t.dtype.kind not in "fiu"
            or not np.isfinite(t).all() or np.any(t < 0)
            or np.any(np.diff(t.astype(float)) <= 0)
            or values.shape[1:2] != (len(t),)):
        raise ValueError("Need increasing temperature_k matching the leading axis")
    return t.astype(float)


def _derive(output, ids):
    """Nonlinear quantities must be evaluated before the committee reduction."""
    def inputs(names):
        rows = [output[n] for n in names]
        if any(r["axes"] != rows[0]["axes"] or
               r["values"].shape != rows[0]["values"].shape for r in rows):
            raise ValueError("Derived properties require matched axes and shapes")
        return rows[0]["axes"], [r["values"] for r in rows]

    def add(key, axes, values):
        if key in output:
            if (output[key]["values"].shape != values.shape
                    or not np.allclose(output[key]["values"], values,
                                       rtol=1e-8, atol=1e-12)):
                raise ValueError(f"Supplied {key} disagrees with member identities")
            if axes != output[key]["axes"]:
                raise ValueError("Derived property axes disagree")
        else:
            output[key] = dict(
                _spread(values, ids, _UNITS[key][0], {}), axes=axes, derived=True
            )

    if "event_rate" in output:
        axes, (rates,) = inputs(["event_rate"])
        events = axes.get("events")
        if (not isinstance(events, list) or not events
                or not all(isinstance(e, str) and e.strip() for e in events)
                or len(set(events)) != len(events) or rates.shape[-1] != len(events)
                or rates.ndim != (3 if "temperature_k" in axes else 2)
                or np.any(rates < 0)):
            raise ValueError("Use ordered, unique event IDs and nonnegative rates")
        total = rates.sum(axis=-1)
        if np.any(total <= 0):
            raise ValueError("No selectable event at an archived state")
        # Competing Poisson hazards. Align events before normalization.
        add("total_rate", {k: v for k, v in axes.items() if k != "events"},
            total)
        add("event_probability", axes, rates / total[..., None])

    if "diffusion_tensor" in output:
        axes, (d,) = inputs(["diffusion_tensor"])
        if (d.ndim != (4 if "temperature_k" in axes else 3)
                or d.shape[-2:] != (3, 3)
                or not np.allclose(d, d.swapaxes(-2, -1), rtol=1e-9, atol=1e-15)):
            raise ValueError("Use symmetric 3x3 Cartesian diffusion tensors")

    if {"sigma_ne", "sigma_charge"} <= output.keys():
        axes, (ne, charge) = inputs(["sigma_ne", "sigma_charge"])
        if charge.ndim > 2:
            raise ValueError("Use scalar or direction-projected conductivity series")
        if np.any(charge <= 0) or np.any(ne < 0):
            raise ValueError("Haven ratios need positive charge and nonnegative NE")
        add("haven_ratio", axes, ne / charge)

    if {"qha_volume", "qha_bulk", "qha_cv"} <= output.keys():
        from canvas.qha.engine import _thermal_derivatives

        axes, (volume, bulk, cv) = inputs(["qha_volume", "qha_bulk", "qha_cv"])
        t = _temperature(axes, volume)
        if (len(t) < 2 or volume.ndim != 2 or np.any(volume <= 0)
                or np.any(bulk <= 0) or np.any(cv < 0)):
            raise ValueError("Need stable one-dimensional QHA series on >=2 points")
        result = np.array([
            _thermal_derivatives(t, v, b, c)[:4]
            for v, b, c in zip(volume, bulk, cv)
        ])
        for index, key in enumerate(("alpha_v", "alpha_l", "b_s", "cp")):
            add("qha_" + key, axes, result[:, index])


def activation(result):
    """Fit log D = log D0 - Ea/(k_B T) per member and direction."""
    from canvas.constants import KB_EV_PER_KELVIN

    row = result["properties"].get("diffusion")
    if row is None or "activation_energy" in result["properties"]:
        raise ValueError("Need diffusion without a duplicate activation energy")
    d = row["values"]
    t = _temperature(row["axes"], d)
    if len(t) < 3 or np.any(t <= 0) or np.any(d <= 0):
        raise ValueError("Fit at least three positive T and D without clipping")
    x = 1 / t
    x -= x.mean()
    energies = -KB_EV_PER_KELVIN * np.einsum(
        "t,mt...->m...", x, np.log(d)
    ) / (x @ x)
    axes = {k: v for k, v in row["axes"].items() if k != "temperature_k"}
    axes["fit_temperature_k"] = t.tolist()
    result["properties"]["activation_energy"] = dict(
        _spread(energies, result["member_ids"], "eV", {}), axes=axes, derived=True
    )


def archived(path):
    """Read independent, aligned arrays with explicit observation identifiers."""
    raw = read_json(path)
    rows = raw.get("members") if isinstance(raw, dict) else None
    if (not isinstance(rows, list) or len(rows) < 2 or set(raw) != {"members"}
            or any(not isinstance(r, dict) or set(r) != {"id", "source", "properties"}
                   or not isinstance(r["properties"], dict) for r in rows)):
        raise ValueError("Expected two or more members with id, source and properties")
    for field in ("id", "source"):
        keys = [r[field] for r in rows]
        if (any(not isinstance(k, str) or not k.strip() for k in keys)
                or len(set(keys)) != len(rows)):
            raise ValueError(f"Each member requires a distinct {field}")
    ids = [r["id"] for r in rows]
    names = rows[0]["properties"].keys()
    if (not names or names - _UNITS.keys()
            or any(r["properties"].keys() != names for r in rows)):
        raise ValueError("Members require the same supported properties")
    result = {}
    for name in names:
        series = [r["properties"][name] for r in rows]
        if any(not isinstance(r, dict) or set(r) - {"unit", "values", "axes", "sampling_se"}
               or "values" not in r for r in series):
            raise ValueError(f"Invalid fields for {name}")
        unit = series[0].get("unit")
        axes = series[0].get("axes")
        if (unit not in _UNITS[name] or not isinstance(axes, dict) or not axes
                or any(r.get("unit") != unit or r.get("axes") != axes for r in series)):
            raise ValueError(f"Unmatched units or axes in {name}")
        values = np.asarray([r["values"] for r in series])
        if values.dtype.kind not in "fiu":
            raise ValueError(f"Invalid values for {name}")
        if name.startswith("qha_") and "temperature_k" not in axes:
            raise ValueError("Missing QHA temperature axis")
        if "temperature_k" in axes:
            _temperature(axes, values)
        result[name] = dict(_spread(values, ids, unit, {}), axes=axes)
        # Preserve individual sampling errors. Correlated model trajectories
        # do not justify adding their variances as if samples were independent.
        if any("sampling_se" in r for r in series):
            err = np.asarray([r.get("sampling_se") for r in series])
            if (err.shape != values.shape or err.dtype.kind not in "fiu"
                    or not np.isfinite(err).all() or np.any(err < 0)):
                raise ValueError(f"Invalid member sampling errors in {name}")
            result[name]["member_sampling_se"] = err
    _derive(result, ids)
    return dict(properties=result, statistic="population_std", member_ids=ids,
                sources=[r["source"] for r in rows], source_sha256=digest_file(path),
                mode="matched_archive")
