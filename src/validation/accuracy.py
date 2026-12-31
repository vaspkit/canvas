"""Accumulate component errors without assigning total energies to atoms."""

from collections import defaultdict
from itertools import groupby, islice

import numpy as np

from canvas.io.extxyz import read_frames
from canvas.train.dataset import unpack


def _samples(p):
    """Keep optional labels and derivative requests aligned with each frame."""
    for frame in read_frames(p["reference_file"]):
        cell, e, f, s = unpack(frame)
        if p.get("energy_key"):
            e = float(cell.info[p["energy_key"]])
        if p.get("forces_key"):
            f = np.asarray(cell.site_properties[p["forces_key"]])
        has_stress = p.get("compute_stress", True) and any(
            k in cell.info for k in ("stress", "REF_stress", "virial", "virials")
        )
        has_force = bool(p.get("forces_key")) or any(
            k in frame["properties"] for k in ("REF_forces", "forces", "force")
        )
        has_energy = bool(p.get("energy_key")) or any(
            k in cell.info for k in ("REF_energy", "energy", "Energy")
        )
        if not (has_force or has_energy or has_stress):
            raise ValueError("Each reference frame needs at least one label")
        yield (has_force, has_stress), (cell, e, f, s, has_energy)


def _predictions(model, p):
    """Batch only consecutive frames requesting the same derivatives."""
    size = p.get("inference_batch", 1)
    index = 0
    for flags, group in groupby(_samples(p), key=lambda item: item[0]):
        options = dict(compute_forces=flags[0], compute_stress=flags[1])
        while samples := [sample for _, sample in islice(group, size)]:
            cells = [sample[0] for sample in samples]
            if "_committee_checks" in p:
                from .disagreement import frame_checks

                # Ensembles evaluate ordered members. Keep their spread from
                # the same forward passes used for the ordinary label errors.
                for sample in samples:
                    result, spread = model.predict(sample[0], **options)
                    p["_committee_checks"].extend(
                        frame_checks(sample, flags, result, spread, p, index)
                    )
                    yield sample, flags, result
                    index += 1
                continue
            if size == 1:
                values = [model.compute(cells[0], **options)]
            else:
                values = model.compute_batch(cells, **options)
            if len(values) != len(samples):
                raise ValueError("Incomplete reference frame batch")
            for sample, result in zip(samples, values):
                yield sample, flags, result


def evaluate(model, p, folder):
    """Write matched label pairs and aggregate absolute and squared errors."""
    from contextlib import ExitStack

    stats = defaultdict(lambda: np.zeros(4))
    files = {}

    def add(group, key, target, actual):
        if np.shape(target) != np.shape(actual) or not np.isfinite(actual).all():
            raise ValueError(f"Invalid {key} prediction for {group}")
        residual = np.abs(np.asarray(actual) - target)
        if not np.isfinite(residual).all():
            raise ValueError(f"Invalid {key} labels for {group}")
        state = stats[group, key]
        state[:3] += [residual.size, residual.sum(), np.sum(residual**2)]
        state[3] = max(state[3], residual.max())
        if group == "all":
            if key not in files:
                path = folder / (key.split("_")[0] + "_parity.dat")
                files[key] = stack.enter_context(path.open("w"))
                files[key].write(f"# reference predicted ({key})\n")
            np.savetxt(
                files[key], np.column_stack((np.ravel(target), np.ravel(actual)))
            )

    with ExitStack() as stack:
        for sample, flags, result in _predictions(model, p):
            cell, e, f, s, has_energy = sample
            has_force, has_stress = flags
            energy, force, sigma = result
            groups = ["all"]
            if p["group_metrics"]:
                groups.append("config:" + str(cell.info.get("config_type", "default")))
            for group in groups:
                if has_energy:
                    add(group, "energy_eV_atom", e / len(cell), energy / len(cell))
                if has_force:
                    add(group, "force_eV_A", f, force)
                if has_stress:
                    if sigma is None or np.shape(sigma) != (3, 3):
                        raise ValueError("Reference stress requires model stress")
                    if not np.allclose(s, s.T) or not np.allclose(sigma, sigma.T):
                        raise ValueError(
                            "Expected symmetric reference and predicted stress"
                        )
                    upper = np.triu_indices(3)
                    add(group, "stress_eV_A3", s[upper], sigma[upper])
            if has_force and p["element_metrics"]:
                for symbol in sorted(set(cell.elements)):
                    mask = np.asarray(cell.elements) == symbol
                    add("element:" + symbol, "force_eV_A", f[mask], force[mask])
    if not stats:
        raise ValueError("Empty reference_file")
    result = {}
    for (group, key), (n, absolute, squared, maximum) in stats.items():
        result.setdefault(group, {})[key] = dict(
            count=int(n),
            mae=absolute / n,
            rmse=float(np.sqrt(squared / n)),
            max_abs=maximum,
        )
    return result
