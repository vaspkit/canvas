"""Postprocess matched wall centers and tracked acoustic branches."""

import numpy as np

from canvas.acoustics.engine import temperature_coefficient
from canvas.ferroelectricity.walls import motion


def wall_endpoints(polar_a, cage_a, period_a, spacing_a, pair):
    """Check two independent twin-wall observables, without inferring barriers.

    Both arrays are [scan, endpoint, wall] in angstrom. The two walls stay
    ordered across periodic wrapping. Each scan must use the same layer
    spacing, period and hop type. Pair motion advances both walls one layer.
    For a single hop only the second wall advances. Reject malformed batches
    and preserve physical rejection reasons for individual endpoint pairs.
    """
    polar, cage = (np.asarray(a, float) for a in (polar_a, cage_a))
    if (polar.ndim != 3 or polar.shape[1:] != (2, 2) or not len(polar)
            or cage.shape != polar.shape or not np.isfinite([polar, cage]).all()):
        raise ValueError("Use matched [scan, 2 endpoints, 2 walls] positions in Å.")
    if (type(pair) is not bool or not np.isfinite([period_a, spacing_a]).all()
            or not 0 < spacing_a < period_a/2):
        raise ValueError("Specify pair and a positive spacing below half the period.")

    def check(centers):
        try:
            travel = motion(centers, period_a, spacing_a, pair)
        except ValueError as error:
            return dict(travel_a=None, reason=str(error))
        return dict(travel_a=travel[-1], reason=None)

    samples = []
    for positions, cages in zip(polar, cage):
        p, c = check(positions), check(cages)
        accepted = p["reason"] is None and c["reason"] is None
        samples.append(dict(polar=p, cage=c, accepted=accepted))
    return dict(samples=samples, accepted_count=sum(x["accepted"] for x in samples))


TOOLS = {
    "wall_endpoints": wall_endpoints,
    "acoustic_tcv": temperature_coefficient,
}
