"""Local structural coverage against an explicit, unlabelled reference bank."""

import numpy as np

from canvas.active_learning.engine import _radial_angular_descriptor
from canvas.active_learning.labeling import structure_from_frame
from canvas.active_learning.local_coverage import EnvironmentBank
from canvas.io.extxyz import read_frames
from canvas.io.json_files import digest_file
from canvas.md.neighborlist import neighbor_list


def _key(cell):
    """Reject repeated geometries, including reordered and wrapped atoms."""
    frac = cell.frac_coords.copy()
    axes = np.asarray(cell.pbc, bool)
    frac[:, axes] = np.round(frac[:, axes] % 1, 10) % 1
    sites = sorted(zip(cell.elements, map(tuple, np.round(frac @ cell.lattice, 8))))
    return tuple(cell.pbc), tuple(cell.lattice.round(8).flat), tuple(sites)


def build_environment_bank(reference, cutoff, threshold):
    """Build once for all observations in the current run."""
    bank = EnvironmentBank()

    def environments(sample):
        pairs = neighbor_list("ijdD", sample, cutoff)
        return _radial_angular_descriptor(sample, pairs, cutoff, 16, local=True)

    def score(sample):
        distances = bank.nearest(environments(sample))
        flagged = np.flatnonzero(distances >= threshold)
        return dict(
            max_distance=float(distances.max()),
            distances=distances.tolist(),
            flagged_atoms_zero_based=flagged.tolist(),
            alert=bool(flagged.size),
        )

    known = set()
    for frame in read_frames(reference):
        sample = structure_from_frame(frame)
        known.add(_key(sample))
        bank.add(environments(sample))
    if not known:
        raise ValueError("Empty domain_reference")
    return score, known


def assess_domain(cell, params):
    """Score local environments without tuning thresholds on the holdout.

    Each center uses 16 radial and angular bins and the nearest same-species
    reference histogram. EnvironmentBank maps L2 distance d to d/sqrt(1+d²).
    The maximum over atoms preserves a single rare or unseen local motif.
    A coverage warning does not establish an error in energy or forces.
    """
    reference = params["domain_reference"]
    holdout = params["domain_holdout"]
    cutoff = params["environment_cutoff"]
    threshold = params["environment_threshold"]
    score, known = build_environment_bank(reference, cutoff, threshold)
    result = dict(
        reference_sha256=digest_file(reference),
        reference_geometries=len(known),
        cutoff_angstrom=cutoff,
        bins=16,
        threshold=threshold,
        query=score(cell),
    )
    if not holdout:
        return result

    counts = dict(tp=0, fp=0, fn=0, tn=0)
    rows = []
    seen = set()
    for i, frame in enumerate(read_frames(holdout)):
        label = frame["info"].get("config_type")
        if label not in ("in_domain", "out_of_domain"):
            raise ValueError("Holdout config_type must be in_domain or out_of_domain")
        sample = structure_from_frame(frame)
        key = _key(sample)
        if key in known or key in seen:
            raise ValueError(f"Repeated reference or holdout geometry at frame {i}")
        seen.add(key)
        row = score(sample)
        positive = label == "out_of_domain"
        outcome = ("t" if positive == row["alert"] else "f") + (
            "p" if row["alert"] else "n"
        )
        counts[outcome] += 1
        rows.append(dict(frame=i, label=label, outcome=outcome, **row))
    if not rows:
        raise ValueError("Empty domain_holdout")
    negatives = counts["tn"] + counts["fp"]
    positives = counts["tp"] + counts["fn"]
    result.update(
        holdout_sha256=digest_file(holdout),
        holdout=rows,
        confusion=counts,
        false_positive_rate=counts["fp"] / negatives if negatives else None,
        false_negative_rate=counts["fn"] / positives if positives else None,
    )
    return result
