"""Cost estimates for central displacements and conservative budget previews."""

from math import isfinite


def displacement_cost(
    primitive_atoms, multiplier, *, reused=False, seconds_per_call=None, peak_bytes=None
):
    """Assume ± Cartesian shifts for each primitive atom, excluding relaxation."""
    if any(type(n) is not int or n < 1 for n in (primitive_atoms, multiplier)):
        raise ValueError("Expected positive atom count and supercell multiplicity.")
    if seconds_per_call is not None and (
        not isfinite(seconds_per_call) or seconds_per_call < 0
    ):
        raise ValueError("Invalid timing calibration.")
    if peak_bytes is not None and (type(peak_bytes) is not int or peak_bytes < 1):
        raise ValueError("Invalid measured peak memory.")
    pairs = 0 if reused else 3 * primitive_atoms
    return dict(
        atoms=primitive_atoms * multiplier,
        displacement_pairs=pairs,
        force_calls=2 * pairs,
        seconds=(
            0
            if reused
            else None
            if seconds_per_call is None
            else 2 * pairs * seconds_per_call
        ),
        calibrated_peak_bytes=peak_bytes,
        scope="Central FD without symmetry reduction or relaxation. "
        "Excludes other stages.",
    )


def budget_preview(request_id, calls, limit, committed, reservations):
    """Quote one request against a snapshot, counting each in-flight ID once."""
    if not request_id or any(
        type(n) is not int or n < 0 for n in (limit, committed, *reservations.values())
    ):
        raise ValueError("Invalid budget snapshot.")
    available = limit - committed - sum(reservations.values())
    if available < 0:
        raise ValueError("Overcommitted budget.")
    if calls is None:
        return dict(action="unknown", available=available, execute=False)
    if type(calls) is not int or calls < 0:
        raise ValueError("Invalid cost.")
    if request_id in reservations:
        if reservations[request_id] != calls:
            raise ValueError("Reservation identity conflict.")
        action = "already_reserved"
    else:
        action = "fits" if calls <= available else "exceeds_budget"
    return dict(action=action, available=available, execute=False)
