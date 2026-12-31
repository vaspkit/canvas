"""Selection and classical rate factors shared by path stationary points."""

import numpy as np

from canvas.constants import PLANCK_CONSTANT_EV_S
from canvas.core.geometry import minimum_image
from canvas.core.selector import AtomSelector


def vibration_mask(images, expr, radius):
    """Keep a common union of periodic shells along the entire path."""
    mask = images[0].selective_mask.copy()
    if not expr:
        return mask
    centers = AtomSelector(images[0]).select(atoms=expr)
    if not len(centers):
        raise ValueError("Empty vibration_atoms selection")
    keep = np.zeros(len(mask), dtype=bool)
    keep[centers] = True
    if radius:
        for image in images:
            xyz = image.cartesian_coords
            for center in centers:
                dr = minimum_image(xyz - xyz[center], image.lattice, image.pbc)
                keep |= np.linalg.norm(dr, axis=1) <= radius
    mask[~keep] = False
    if not mask.any():
        raise ValueError("No active vibration coordinates")
    return mask


def vineyard(initial, saddle):
    """Return ln(ν₀/Hz) from positive hν in eV. Exclude one unstable mode."""
    if len(initial) != len(saddle) + 1:
        raise ValueError("Expected exactly one fewer stable mode at the saddle")
    for q in (initial, saddle):
        if not np.all(np.isfinite(q) & (q > 0)):
            raise ValueError("Vineyard requires finite positive stable quanta")
    return float(np.log(initial).sum() - np.log(saddle).sum()
                 - np.log(PLANCK_CONSTANT_EV_S))



def elementary_event(result, step, report, *, use_mic, degeneracy=1):
    """Export a verified fixed-cell event with labelled images and winding.

    The rate rows are per channel. Each explicit translation has multiplicity
    one unless the caller supplies a verified symmetry degeneracy separately.
    """
    if (not result.is_converged or not result.climbing_active
            or report["profile"] != "E" or step.get("status") != "first_order"
            or step.get("downhill", {}).get("status") != "connected"):
        raise ValueError("Event export requires a verified, connected fixed-cell saddle.")
    if type(degeneracy) is not int or degeneracy < 1:
        raise ValueError("Expected positive integer event degeneracy.")
    a, peak, b = [step[k] for k in ("left_minimum", "image", "right_minimum")]
    matches = [row["matches"] for row in step["downhill"]["branches"]]
    if sorted(matches) != [[a], [b]]:
        raise ValueError("Both signed branches must match distinct endpoints.")
    chain = result.path_structures[a:b+1]
    source = chain[0]
    ids = source.site_properties.get("id")
    if ids is not None and (len(set(ids)) != source.num_atoms
                            or np.asarray(ids).dtype.kind not in "iu"):
        raise ValueError("Require unique integer atom IDs.")
    for state in chain:
        if (not np.array_equal(state.elements, source.elements)
                or not np.array_equal(state.site_properties.get("id"), ids)
                or not np.array_equal(state.selective_mask, source.selective_mask)
                or not np.array_equal(state.pbc, source.pbc)
                or not np.allclose(state.lattice, source.lattice, rtol=0, atol=1e-10)):
            raise ValueError("Event identity, constraints, PBC or fixed lattice changed.")
    xyz = np.asarray([s.cartesian_coords for s in chain])
    delta = np.diff(xyz, axis=0)
    if use_mic:
        delta = minimum_image(delta, source.lattice, source.pbc)
    jump = delta.sum(axis=0)
    if (not np.isfinite(delta).all() or np.max(np.abs(jump)) < 1e-8
            or np.any(np.abs(delta[:, ~source.selective_mask]) > 1e-8)):
        raise ValueError("Collapsed or constrained event displacement.")
    mask = np.asarray(report["vibration_mask"], bool)
    if mask.shape != source.selective_mask.shape or np.any(mask & ~source.selective_mask):
        raise ValueError("Incompatible rate subspace.")
    energy = np.asarray(result.energies)[[a, peak, b]]
    barriers = energy[1] - energy[[0, 2]]
    if (np.any(barriers <= 0) or not np.isfinite(energy).all()
            or not np.allclose(barriers, [step["forward_eV"], step["reverse_eV"]],
                               rtol=0, atol=1e-10)):
        raise ValueError("Inconsistent barriers for the identified saddle.")
    frac = xyz @ np.linalg.inv(source.lattice)
    frac[:, :, np.asarray(source.pbc, bool)] %= 1
    offset = jump @ np.linalg.inv(source.lattice) - (frac[-1] - frac[0])
    return dict(
        initial_fractional=frac[0].tolist(), final_fractional=frac[-1].tolist(),
        saddle_fractional=frac[peak-a].tolist(), elements=list(source.elements),
        atom_ids=None if ids is None else np.asarray(ids).tolist(),
        pbc=np.asarray(source.pbc).tolist(), lattice_A=source.lattice.tolist(),
        selective_mask=source.selective_mask.tolist(), vibration_mask=mask.tolist(),
        masses_amu=report["vibration_masses_amu"], degeneracy=degeneracy,
        displacement_A=jump.tolist(), image_shift=np.rint(offset).astype(int).tolist(),
        saddle_displacement_A=delta[:peak-a].sum(axis=0).tolist(),
        energies_eV=energy.tolist(), forward_eV=float(barriers[0]),
        reverse_eV=float(barriers[1]), reaction_eV=float(energy[2]-energy[0]),
        rates_per_channel=step.get("rates", []),
    )


def verify_reverse_event(event, reverse, *, position_tol_a=1e-4, energy_tol_ev=1e-6):
    """Reject a reversed hop that changes endpoints, constraints or saddle."""
    if not np.isfinite([position_tol_a, energy_tol_ev]).all() or min(
            position_tol_a, energy_tol_ev) <= 0:
        raise ValueError("Require finite positive tolerances.")
    for key in ("elements", "atom_ids", "pbc", "selective_mask", "vibration_mask",
                "masses_amu", "degeneracy", "lattice_A"):
        if event[key] != reverse[key]:
            raise ValueError(f"Reverse event changed {key}.")
    from canvas.constants import KB_EV_PER_KELVIN

    cell = np.asarray(event["lattice_A"])
    for row in (event, reverse):
        initial, saddle, final = row["energies_eV"]
        expected = [saddle-initial, saddle-final, final-initial]
        saved = [row[k] for k in ("forward_eV", "reverse_eV", "reaction_eV")]
        if not np.allclose(saved, expected, atol=energy_tol_ev, rtol=0):
            raise ValueError("Barriers and reaction energy disagree with stationary energies.")
        shifts = np.asarray(row["image_shift"])
        offset = np.subtract(row["final_fractional"], row["initial_fractional"])
        if (shifts.shape != offset.shape or shifts.dtype.kind not in "iu"
                or shifts[:, ~np.asarray(row["pbc"], bool)].any()
                or not np.allclose((offset+shifts) @ cell, row["displacement_A"],
                                   atol=position_tol_a, rtol=0)):
            raise ValueError("Displacement disagrees with labelled endpoint images.")
    rates, opposite = event["rates_per_channel"], reverse["rates_per_channel"]
    if len(rates) != len(opposite):
        raise ValueError("Reverse event changed temperature grid.")
    for a, b in zip(rates, opposite):
        if a["temperature_K"] != b["temperature_K"] or a["rate_model"] != b["rate_model"]:
            raise ValueError("Reverse event changed rate model or temperature.")
        kt = KB_EV_PER_KELVIN*a["temperature_K"]
        if not np.allclose(kt*np.array([a["forward_log_rate"], a["reverse_log_rate"]]),
                           kt*np.array([b["reverse_log_rate"], b["forward_log_rate"]]),
                           atol=energy_tol_ev, rtol=0):
            raise ValueError("Reverse event changed channel rates.")
    for first, second in (("initial", "final"), ("final", "initial"), ("saddle", "saddle")):
        dx = np.subtract(event[first+"_fractional"], reverse[second+"_fractional"]) @ cell
        dx = minimum_image(dx, cell, event["pbc"])
        if not np.isfinite(dx).all() or np.linalg.norm(dx, axis=1).max() > position_tol_a:
            raise ValueError(f"Reverse event changed {first} structure.")
    jump = np.asarray(event["displacement_A"])
    if (not np.allclose(jump, -np.asarray(reverse["displacement_A"]),
                        rtol=0, atol=position_tol_a)
            or not np.allclose(np.subtract(event["saddle_displacement_A"], jump),
                               reverse["saddle_displacement_A"], rtol=0, atol=position_tol_a)
            or not np.allclose(event["energies_eV"], reverse["energies_eV"][::-1],
                               rtol=0, atol=energy_tol_ev)):
        raise ValueError("Reverse event changed winding, saddle or energies.")
    return True



def activation_volume(pressure_gpa, events, barrier_ev, *, approximation,
                      max_fractional_change):
    """Slope of matched activation free energy or static enthalpy versus hydrostatic P.

    Each event must have been independently confirmed under the same mapping
    and constraints. A branch switch makes numerical differentiation invalid.
    """
    from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA

    pressure, barrier = np.asarray(pressure_gpa, float), np.asarray(barrier_ev, float)
    if (pressure.ndim != 1 or barrier.shape != pressure.shape or len(pressure) < 3
            or not np.isfinite([pressure, barrier]).all() or np.any(np.diff(pressure) <= 0)
            or np.any(barrier <= 0) or len(events) != len(pressure)
            or approximation not in ("free_energy", "static_enthalpy")
            or not 0 < max_fractional_change < .5):
        raise ValueError("Supply increasing pressures, positive barriers and a matching model.")
    for a, b in zip(events, events[1:]):
        for key in ("atom_ids", "elements", "pbc", "selective_mask", "vibration_mask",
                    "image_shift", "masses_amu", "degeneracy"):
            if a[key] != b[key]:
                raise ValueError(f"Channel changed {key} across pressure series.")
        for key in ("initial_fractional", "final_fractional", "saddle_fractional"):
            delta = np.subtract(a[key], b[key]).astype(float)
            periodic = np.asarray(a["pbc"], bool)
            delta[:, periodic] -= np.rint(delta[:, periodic])
            if not np.isfinite(delta).all() or np.max(abs(delta)) > max_fractional_change:
                raise ValueError(f"Channel changed {key} across pressure series.")
    slope, intercept = np.polyfit(pressure, barrier, 1)
    return dict(activation_volume_a3=slope*EV_PER_ANGSTROM_CUBED_TO_GPA,
                pairwise_a3=np.diff(barrier)/np.diff(pressure)*EV_PER_ANGSTROM_CUBED_TO_GPA,
                residual_ev=barrier-intercept-slope*pressure,
                pressure_gpa=pressure, approximation=approximation)
