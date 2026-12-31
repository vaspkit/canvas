"""Adaptive full-band refinement and discrete barrier analysis."""

import numpy as np
from scipy.signal import find_peaks

from canvas.core.geometry import minimum_image


def choose_interval(steps, profile, ratio):
    """Return the zero-based left index and dimensionless AutoNEB scores.

    steps has shape (segments, atoms [+ 2], 3) in Å. The two optional
    rows encode scaled log strain. Normalize E (or H in eV) to u in [0,1].
    The energy gap is |Δ(u²)|/2. A flat profile uses geometry alone.
    """
    lengths = np.linalg.norm(steps, axis=(1, 2))
    chord = np.linalg.norm(steps.sum(axis=0))
    if not np.isfinite(lengths).all() or min(lengths) < 1e-12:
        raise ValueError("AutoNEB requires distinct adjacent images")
    if not np.isfinite(profile).all():
        raise ValueError("Nonfinite AutoNEB profile")
    space = lengths / (chord if chord > 1e-12 else lengths.sum())
    span = np.ptp(profile)
    u = (profile - np.min(profile)) / span if span else np.zeros_like(profile)
    energy = np.abs(np.diff(u**2)) / 2
    geometric = space.max() > ratio * energy.max()
    if geometric:
        # The d-term dot product, sqrt and common normalization have
        # relative roundoff bounded by gamma_(d+2), with u = eps/2.
        # Equal scores can differ by 2*gamma/(1+gamma) = (d+2)*eps
        # relative to their computed maximum. Keep that maximum for
        # the branch and report, and break unresolved ties in path order.
        d = np.size(steps[0])
        bound = (d + 2) * np.finfo(space.dtype).eps * space.max()
        index = int(np.argmax(space.max() - space <= bound))
    else:
        index = int(np.argmax(energy))
    return dict(left=index, criterion="space" if geometric else "energy",
                space=float(space.max()), energy=float(energy.max()))


def configure_stage(engine):
    """Rebuild series spring weights from the ordered split history."""
    weights = [1.] * (engine.params["image_count"] + 1)
    for event in engine.insertions:
        i = event["left"]
        if type(i) is not int or not 0 <= i < len(weights):
            raise ValueError("Invalid AutoNEB split index")
        # Two springs of stiffness 2k in series retain stiffness k.
        weights[i:i+1] = [2 * weights[i]] * 2
    if len(weights) != engine.n_images + 1:
        raise ValueError("Inconsistent AutoNEB checkpoint size")
    engine.force_engine.segment_weights = weights
    engine.climbing_image = bool(engine.params["climb_image"] and
                                 engine.n_images == engine.params["max_images"])


def insert_image(engine, result):
    """Bisect one segment in the optimizer metric and restart its dynamics."""
    images = engine.all_structures
    if engine.cell:
        coords = engine.band_coordinates
        steps = np.diff(coords, axis=0)
        profile = result.enthalpies
    else:
        coords = np.array([s.cartesian_coords for s in images])
        steps = np.diff(coords, axis=0)
        if engine.use_mic:
            steps = minimum_image(steps, images[0].lattice, images[0].pbc)
        steps *= images[0].selective_mask
        profile = result.energies
    event = choose_interval(steps, profile, engine.params["space_energy_ratio"])
    i = event["left"]
    midpoint = coords[i] + steps[i] / 2
    if engine.cell:
        image = engine.cell.image(engine.initial_structure, midpoint)
    else:
        image = images[i].copy()
        image.cartesian_coords = midpoint
    if engine.params["check_initial_path"]:
        from .validation import check_path

        check_path([images[0], image, images[-1]], engine.params["min_distance_ratio"])
    if engine.cell:
        engine.band_coordinates = np.insert(coords, i + 1, midpoint, axis=0)
    else:
        energy, force = engine._evaluate_structure(image)
        engine.energies = np.insert(engine.energies, i + 1, energy)
        engine.true_forces.insert(i + 1, force)
    images.insert(i + 1, image)
    engine.insertions.append(event)
    engine.n_images += 1
    engine.start_step = 1
    engine._reset_optimizer()
    configure_stage(engine)
    if engine.cell:
        # The SSNEB evaluator fills all slots before checkpointing.
        engine.energies = np.empty(len(images))
        engine.true_forces = [None] * len(images)


def candidates(result, prominence):
    """Locate sampled peaks, counting a roundoff-level plateau once at its center."""
    if not np.isfinite(prominence) or prominence < 0:
        raise ValueError("saddle_prominence must be finite and nonnegative")
    y = result.energies if result.enthalpies is None else result.enthalpies
    # Only the peak topology uses a copy. Keep raw eV barriers and energies.
    profile = np.array(y, dtype=float, copy=True)
    for i in range(1, len(profile)):
        tol = 16 * np.finfo(float).eps * max(1., abs(profile[i - 1]))
        if abs(profile[i] - profile[i - 1]) <= tol:
            profile[i] = profile[i - 1]
    peaks, props = find_peaks(profile, prominence=prominence, plateau_size=True)
    # Each intervening basin is shared by the two neighboring retained peaks.
    boundaries = np.r_[0, peaks, len(y) - 1]
    basins = [int(a + np.argmin(y[a:b+1]))
              for a, b in zip(boundaries, boundaries[1:])]
    records = []
    for k, peak in enumerate(peaks):
        left, right = basins[k:k+2]
        checked = (result.saddle_check or {}).get("status") == "first_order"
        confirmed = checked and peak == result.climbing_index
        if result.multi_ci is not None:
            confirmed = any(
                step["image"] == peak and step["status"] == "first_order"
                for step in result.multi_ci["steps"]
            )
        records.append(dict(
            image=int(peak), left_minimum=left, right_minimum=right,
            coordinate_A=float(result.reaction_coordinates[peak]),
            forward_eV=float(y[peak] - y[left]),
            reverse_eV=float(y[peak] - y[right]),
            prominence_eV=float(props["prominences"][k]),
            plateau_size=int(props["plateau_sizes"][k]),
            status="first_order" if confirmed else "candidate",
        ))
    return records
