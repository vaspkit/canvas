"""Refine a chain of elementary steps and verify its stationary points."""

import math

import numpy as np
from scipy.linalg import eigvalsh

from canvas.constants import (
    AMU_TO_KG,
    EV_TO_JOULE,
    KB_EV_PER_KELVIN,
    PLANCK_CONSTANT_EV_S,
)

from .kinetics import vibration_mask, vineyard
from .rigid import spaces, stationary_basis
from .validation import _active_basis, projected_hessian


def bind_segments(engine, indices):
    """Restore alternating peak and basin indices, excluding fixed endpoints."""
    if (not indices or len(indices) % 2 != 1
            or any(type(i) is not int or not 1 <= i <= engine.n_images
                   for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("Invalid multi-CI checkpoint topology")
    engine.force_engine.climbers = tuple(indices[::2])
    engine.force_engine.basins = tuple(indices[1::2])


def begin_refinement(engine, result):
    """Freeze the peak identities after ordinary band equilibration."""
    peaks = result.find_saddles(engine.params["saddle_prominence"])
    if not peaks:
        raise ValueError("No interior peaks resolved. Check sampling and prominence.")
    if any(p["plateau_size"] > 1 for p in peaks):
        raise ValueError("Ambiguous peak plateau. Change the image spacing.")
    if peaks[0]["left_minimum"] != 0 or peaks[-1]["right_minimum"] != engine.n_images + 1:
        raise ValueError("Multi-CI needs terminal minima. Check endpoints and prominence.")
    indices = []
    for i, peak in enumerate(peaks):
        if i:
            indices.append(peak["left_minimum"])
        indices.append(peak["image"])
    bind_segments(engine, indices)
    engine.start_step = 1
    engine._reset_optimizer()


def _atomic_quanta(engine, image, basis, hessian, expected, threshold, mask):
    """Return stable h*nu in eV, or None for unresolved/strain-only saddles.

    Strain has no physical mass. Use the clamped-cell atomic block at each
    stationary geometry. Map reference displacements to current Cartesian Å
    and remove center-of-mass motion on unrestricted translation axes.
    """
    n = 3 * image.num_atoms
    count = int(np.count_nonzero(np.linalg.norm(basis[:n], axis=0) > .5))
    block = hessian[:count, :count]
    values = np.linalg.eigvalsh(block)
    if (not count or np.any(abs(values) <= threshold)
            or np.sum(values < 0) != expected):
        return None
    stretch = np.linalg.solve(engine.initial_structure.lattice, image.lattice)
    masses = np.asarray(engine.params["vibration_masses"] or image.masses, float)
    if masses.shape != (image.num_atoms,):
        raise ValueError("vibration_masses must contain one mass per atom")
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("HTST requires finite positive masses in amu")
    modes = basis[:n, :count].T.reshape(count, -1, 3) @ stretch
    axes = mask.all(axis=0)
    if mask.all() and not np.any(image.pbc):
        # Quotient out rigid motion again in the physical mass metric.
        # For unequal masses geometric and mass-weighted complements differ.
        rigid, _ = spaces(image.cartesian_coords, masses, True)
        weighted = (modes * np.sqrt(masses)[None, :, None]).reshape(count, n)
        weighted -= (weighted @ rigid) @ rigid.T
        mass = weighted @ weighted.T
    elif axes.any():
        t = stretch[axes]
        projector = t.T @ np.linalg.solve(t @ t.T, t)
        modes -= np.average(modes, weights=masses, axis=1)[:, None] @ projector
    if np.any(image.pbc) or not mask.all():
        mass = np.einsum("iak,jak,a->ij", modes, modes, masses)
    omega2 = eigvalsh(block, mass) * EV_TO_JOULE / (1e-20 * AMU_TO_KG)
    scale = PLANCK_CONSTANT_EV_S / (2 * np.pi)
    return scale*np.sqrt(omega2[expected:]), (
        float(scale*np.sqrt(-omega2[0])) if expected else None
    )


def _inspect(engine, result, index, basis, mask):
    image = result.path_structures[index]
    basis = stationary_basis(image, mask, basis)
    forces = result.true_forces[index]
    coords = image.cartesian_coords
    stress = 0.
    if engine.cell:
        coords = engine.band_coordinates[index]
        joint = engine.cell.force(image, forces, result.stresses[index])
        stress = float(engine.cell.residual(image, joint))
        forces = joint[:-2]
    fmax = float(np.linalg.norm(forces, axis=1).max())
    matrix, asym = projected_hessian(
        engine, coords, basis, engine.params["vib_step_size"]
    )
    values = np.linalg.eigvalsh(matrix)
    threshold = max(engine.params["curvature_tol"], asym)
    negative = int(np.sum(values < -threshold))
    expected = int(index in engine.force_engine.climbers) if engine.params[
        "multi_ci"] else int(index == result.climbing_index)
    resolved = bool(np.all(abs(values) > threshold))
    valid = bool(resolved and negative == expected and fmax <= engine.force_tol
                 and (not engine.cell or stress <= engine.cell.tol))
    record = dict(image=index, eigenvalues_eV_A2=values.tolist(),
                  derivative_method=engine.hessian_method,
                  asymmetry_eV_A2=asym, resolved=resolved, negative=negative,
                  force_max_eV_A=fmax, cell_residual=stress, passed=valid)
    quanta = None
    if valid and engine.params["rate_temperatures"]:
        spectrum = _atomic_quanta(engine, image, basis, matrix, expected, threshold, mask)
        if spectrum is not None:
            quanta, unstable = spectrum
            if unstable is not None:
                record["imaginary_quantum_abs_eV"] = unstable
            record["stable_quanta_eV"] = quanta.tolist()
    direction = None
    if valid and expected and engine.params["downhill_check"]:
        direction = basis @ np.linalg.eigh(matrix)[1][:, 0]
    return record, quanta, direction


def _rates(peak, spectra, temperatures, model="htst", unstable=None):
    """Quantum harmonic TST with unit transmission and one unstable mode."""
    rows = []
    for temperature in temperatures:
        kt = KB_EV_PER_KELVIN * temperature
        # F_vib = sum(hν/2 + kT ln[1-exp(-hν/kT)]), including ZPE once.
        free = [float(np.sum(q/2 + kt*np.log(-np.expm1(-q/kt)))) for q in spectra]
        row = dict(temperature_K=temperature, vibrational_free_eV=free,
                   rate_model=model)
        for direction, basin in (("forward", 0), ("reverse", 2)):
            activation = peak[direction + "_eV"] + free[1] - free[basin]
            log_rate = math.log(kt / PLANCK_CONSTANT_EV_S) - activation / kt
            pref = vineyard(spectra[basin], spectra[1])
            zpe = float((spectra[1].sum() - spectra[basin].sum()) / 2)
            row[direction + "_static_barrier_eV"] = peak[direction + "_eV"]
            row[direction + "_free_barrier_eV"] = activation
            row[direction + "_zpe_shift_eV"] = zpe
            row[direction + "_zpe_barrier_eV"] = peak[direction + "_eV"] + zpe
            row[direction + "_log_prefactor_Hz"] = pref
            row[direction + "_prefactor_Hz"] = (
                math.exp(pref) if -744 < pref < 709 else None)
            if model == "vineyard":
                activation = peak[direction + "_eV"]
                log_rate = pref - activation / kt
            row[direction + "_activation_eV"] = activation
            row[direction + "_log_rate"] = log_rate
            # Keep the logarithm available to KMC outside binary64 range.
            with np.errstate(over="ignore", under="ignore"):
                rate = float(np.exp(log_rate))
            row[direction + "_s_inv"] = rate if 0 < rate < math.inf else None
        # ln(k_f/k_r) = -ΔF/(k_B T). Classical oscillators contribute
        # k_B T ln(hν/k_B T) per mode, with equal endpoint dimensions.
        delta = peak["forward_eV"] - peak["reverse_eV"]
        if model == "vineyard":
            delta += kt * (np.log(spectra[2]).sum() - np.log(spectra[0]).sum())
        else:
            delta += free[2] - free[0]
        row["balance_residual"] = float(
            row["forward_log_rate"] - row["reverse_log_rate"] + delta / kt
        )
        if unstable is not None:
            # High-temperature expansion in x = h |nu_imag| / (k_B T).
            # Preserve bare rates. Do not extrapolate into deep tunneling.
            x = unstable / kt
            row["wigner_high_temperature"] = bool(x < 1.)
            row["wigner_factor"] = float(1.+x*x/24.) if x < 1. else None
            for d in ("forward", "reverse"):
                raw = row[d + "_s_inv"]
                row[d + "_wigner_s_inv"] = (
                    raw*row["wigner_factor"] if x < 1. and raw is not None else None
                )
        rows.append(row)
    return rows


def finish_refinement(engine, result):
    """Audit each distinct image once and share intermediate basin spectra."""
    peaks = result.find_saddles(engine.params["saddle_prominence"])
    result.saddle_candidates = peaks
    report = dict(status="not_converged", profile="H" if engine.cell else "E",
                  cell_unit=engine.cell.unit if engine.cell else None,
                  step_A=engine.params["vib_step_size"],
                  tolerance_eV_A2=engine.params["curvature_tol"],
                  temperatures_K=engine.params["rate_temperatures"],
                  climbers=list(engine.force_engine.climbers),
                  basins=list(engine.force_engine.basins), points=[], steps=peaks)
    if engine.params["multi_ci"]:
        result.multi_ci = report
    else:
        report["climbers"] = [result.climbing_index]
        result.saddle_check = report
    if not result.is_converged or not result.climbing_active:
        return
    if (not peaks or [p["image"] for p in peaks] != report["climbers"]
            or peaks[0]["left_minimum"] != 0
            or peaks[-1]["right_minimum"] != engine.n_images + 1
            or [p["left_minimum"] for p in peaks[1:]] != report["basins"]
            or any(p["plateau_size"] > 1 for p in peaks)):
        report["status"] = "topology_changed"
        return
    mask = vibration_mask(result.path_structures, engine.params["vibration_atoms"],
                          engine.params["vibration_radius"])
    basis = _active_basis(engine, mask)
    report["vibration_mask"] = mask.tolist()
    report["vibration_atom_ids"] = (np.flatnonzero(mask.any(axis=1)) + 1).tolist()
    report["mobile_components"] = int(mask.sum())
    report["partial_hessian"] = not np.array_equal(
        mask, engine.initial_structure.selective_mask)
    report["vibration_masses_amu"] = engine.params["vibration_masses"] or list(
        result.path_structures[0].masses)
    cache = {}
    temperatures = engine.params["rate_temperatures"]
    for peak in peaks:
        ids = (peak["left_minimum"], peak["image"], peak["right_minimum"])
        for index in ids:
            if index not in cache:
                cache[index] = _inspect(engine, result, index, basis, mask)
                report["points"].append(cache[index][0])
        if not all(cache[i][0]["passed"] for i in ids):
            peak["status"] = "unverified"
            continue
        if engine.params["downhill_check"]:
            from .downhill import trace

            audit = trace(engine, result.path_structures, peak, cache[ids[1]][2])
            peak["downhill"] = audit
            if audit["status"] != "connected":
                peak["status"] = "unverified"
                continue
        peak["status"] = "first_order"
        if temperatures:
            spectra = [cache[i][1] for i in ids]
            if (any(q is None for q in spectra)
                    or len(spectra[0]) != len(spectra[1]) + 1
                    or len(spectra[2]) != len(spectra[0])):
                peak["rate_status"] = "atomic_spectrum_incompatible"
            else:
                peak["rate_status"] = "clamped_cell" if engine.cell else "fixed_cell"
                unstable = (cache[ids[1]][0]["imaginary_quantum_abs_eV"]
                            if engine.params["wigner"] else None)
                peak["rates"] = _rates(peak, spectra, temperatures,
                                       engine.params["rate_model"], unstable)
        if not engine.cell and engine.params["downhill_check"]:
            from .kinetics import elementary_event

            try:
                peak["event"] = elementary_event(result, peak, report, use_mic=engine.use_mic)
            except ValueError as exc:
                peak.update(status="unverified", event_error=str(exc))
                peak.pop("rates", None)
    passed = all(p["status"] == "first_order" for p in peaks)
    report["status"] = "verified" if passed else "unverified"
    if temperatures:
        report["rates_available"] = all("rates" in p for p in peaks)


def sample_path(report, state, temperature, rng):
    """Draw one reversible nearest-basin event on a verified linear path."""
    from canvas.mc.kmc import sample_log_rates

    if not report or report["status"] != "verified":
        raise ValueError("KMC requires verified multi-CI steps")
    targets, logs = [], []
    for step in report["steps"]:
        left, right = step["left_minimum"], step["right_minimum"]
        if state not in (left, right):
            continue
        direction = "forward" if state == left else "reverse"
        row = next((r for r in step.get("rates", [])
                    if r["temperature_K"] == temperature), None)
        if row is None:
            raise ValueError("No verified rates at that temperature")
        targets.append(right if state == left else left)
        logs.append(row[direction + "_log_rate"])
    return sample_log_rates(targets, logs, rng)
