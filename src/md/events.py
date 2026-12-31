"""Measurements on identified trajectories and independent state tables."""

from collections import Counter

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from ._geometry import neighbor_vectors


def _species(elements, edges):
    adjacency = [set() for _ in elements]
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    unseen = set(range(len(elements)))
    counts = Counter()
    while unseen:
        pending = [unseen.pop()]
        composition = Counter()
        while pending:
            i = pending.pop()
            composition[elements[i]] += 1
            new = adjacency[i] & unseen
            unseen -= new
            pending.extend(new)
        formula = "".join(e + (str(n) if n > 1 else "") for e, n in sorted(composition.items()))
        counts[formula] += 1
    return counts


def reactive_analysis(coords, cells, pbc, elements, ids, dt_fs, thresholds, min_frames):
    """Distance graph with hysteresis. Report transitions at confirmation."""
    if not thresholds or type(min_frames) is not int or min_frames < 1:
        raise ValueError("Supply pair thresholds and a positive integer persistence.")
    limits = {}
    for name, (form, drop) in thresholds.items():
        pair = tuple(sorted(name.split("-")))
        if (len(pair) != 2 or not set(pair) <= set(elements) or pair in limits
                or not 0 < form < drop or not np.isfinite(drop)):
            raise ValueError("Supply each A-B once with 0 < form < break in angstrom.")
        limits[pair] = form, drop
    radius = max(drop for form, drop in limits.values())
    bonds, pending, network = set(), Counter(), Counter()
    events, species = [], []
    for frame, (xyz, cell) in enumerate(zip(coords, cells)):
        graph = neighbor_vectors(xyz, cell, radius, pbc)
        desired = set()
        for i, row in enumerate(graph):
            for j, dr in row:
                if j <= i:
                    continue
                limits_ij = limits.get(tuple(sorted((elements[i], elements[j]))))
                if limits_ij and np.linalg.norm(dr) < limits_ij[int((i, j) in bonds)]:
                    desired.add((i, j))
        if frame == 0:
            bonds = desired.copy()
        pending = Counter({e: pending[e]+1 for e in bonds ^ desired})
        for edge in sorted(pending):
            if pending[edge] < min_frames:
                continue
            i, j = edge
            bonds.symmetric_difference_update([edge])
            events.append(dict(kind="formed" if edge in bonds else "broken",
                               atom_ids=[ids[i], ids[j]], onset_frame=frame-min_frames+1,
                               confirmed_frame=frame, confirmed_fs=frame*dt_fs))
            del pending[edge]
        current = _species(elements, bonds)
        if species and current != species[-1]:
            before = " + ".join(sorted((species[-1] - current).elements()))
            after = " + ".join(sorted((current - species[-1]).elements()))
            network[f"{before} -> {after}"] += 1
        species.append(current)
    return dict(events=events, species=list(map(dict, species)), network=dict(network),
                frame_interval_fs=dt_fs, min_frames=min_frames, pending_count=len(pending),
                thresholds_a=thresholds, atom_ids=ids)


def plastic_order(coords, elements, cell, labels, cutoff, pbc=(True, True, True)):
    """Associate initial unlike-neighbor fraction with next-frame D²min.

    Match supplied positive grain labels by unique mutual maximum overlap.
    A split, merger or tie without a one-to-one match is unresolved.
    """
    from .ordering import compute_nonaffine_d2min

    xyz, grains = np.asarray(coords, float), np.asarray(labels)
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or len(xyz) < 2 or len(elements) != xyz.shape[1]
            or not np.isfinite(xyz).all() or grains.shape != xyz.shape[:2]
            or np.any(grains < 1) or np.any(grains != grains.astype(int))):
        raise ValueError("Supply matching positions and positive atomwise grain labels.")
    previous = grains[0].astype(int)
    result = []
    for a, b, current in zip(xyz, xyz[1:], grains[1:]):
        p, c = np.unique(previous), np.unique(current)
        overlap = (previous[None, :] == p[:, None]).astype(int) @ (current[:, None] == c)
        mutual = ((overlap == overlap.max(0)) & (overlap == overlap.max(1)[:, None]))
        if (not np.all(mutual.sum(0) == 1) or not np.all(mutual.sum(1) == 1)
                or not np.all((overlap == overlap.max(0)).sum(0) == 1)
                or not np.all((overlap == overlap.max(1)[:, None]).sum(1) == 1)):
            raise ValueError("Ambiguous grain identity across frames.")
        stable = p[mutual.argmax(0)][np.searchsorted(c, current)]
        graph = neighbor_vectors(a, cell, cutoff, pbc)
        order = np.array([np.mean([elements[i] != elements[j] for j, _ in row])
                          if row else np.nan for i, row in enumerate(graph)])
        fit = compute_nonaffine_d2min(a, b, cell, cutoff=cutoff, pbc=pbc)
        d = fit["d2min_a2"]
        valid = fit["valid"] & np.isfinite(order)
        corr = None
        if valid.sum() > 1 and np.ptp(order[valid]) and np.ptp(d[valid]) > 1e-24:
            corr = float(np.corrcoef(order[valid], d[valid])[0,1])
        result.append(dict(stable_labels=stable, changed_grain=stable != previous,
                           unlike_fraction=order, d2min_a2=d, valid=valid, pearson=corr))
        previous = stable
    return result


def cascade_damage(coords, cell, pbc, reference_sites_a, dt_fs):
    """Count Wigner-Seitz defects against a fixed, supplied pristine lattice."""
    from canvas.local_structure.populations import _nearest_sites

    sites = np.asarray(reference_sites_a, float)
    if sites.shape != coords[0].shape or not np.isfinite(sites).all():
        raise ValueError("Require one pristine site per atom in the same fixed cell.")
    vacancies, excess, empty_sites, crowded_sites = [], [], [], []
    basis = cell[np.array(pbc, bool)]
    for xyz in coords:
        owner, _ = _nearest_sites(xyz, sites, basis)
        counts = np.bincount(owner, minlength=len(sites))
        empty_sites.append(np.flatnonzero(counts == 0).tolist())
        crowded_sites.append(np.flatnonzero(counts > 1).tolist())
        vacancies.append(len(empty_sites[-1]))
        excess.append(int(np.maximum(counts-1, 0).sum()))
    recovery = np.maximum(-np.diff(vacancies, prepend=vacancies[0]), 0)
    return dict(time_fs=np.arange(len(coords))*dt_fs, observation_fs=(len(coords)-1)*dt_fs,
                vacancies=vacancies, interstitials=excess, empty_sites=empty_sites,
                crowded_sites=crowded_sites, recovered_pairs=recovery.tolist(),
                residual_pairs=vacancies[-1])


def displacement_bounds(direction, energies_ev, residual_pairs, observation_fs):
    """Bracket a directional threshold from monotone, matched-duration runs."""
    u, e, pairs = map(lambda x: np.asarray(x, float), (direction, energies_ev, residual_pairs))
    if (u.shape != (3,) or not np.all(np.isfinite(u)) or not np.linalg.norm(u)
            or not np.isfinite(observation_fs) or observation_fs <= 0
            or e.ndim != 1 or e.shape != pairs.shape or len(e) < 2 or min(e) <= 0
            or not np.isfinite([e, pairs]).all() or np.any(np.diff(e) <= 0)
            or np.any(pairs < 0) or np.any(pairs != pairs.astype(int))):
        raise ValueError("Require a direction and ordered energies with observed residual counts.")
    crossings = np.flatnonzero(np.diff(pairs > 0))
    bracket = None
    if len(crossings) == 1 and pairs[0] == 0:
        i = crossings[0]
        bracket = e[i:i+2].tolist()
    return dict(direction=u/np.linalg.norm(u), interval_ev=bracket, observation_fs=observation_fs)


def hugoniot(reference, states, mass_amu, tolerance_ev, *, front_time_ps=None, front_a=None):
    """Screen compressed states (GPa, Å³/atom, eV/atom) and measure a supplied wavefront."""
    from scipy.constants import atomic_mass

    p0, v0, e0 = reference
    rows = np.asarray(states, float)
    if (rows.ndim != 2 or rows.shape[1] != 3 or not len(rows) or not np.isfinite(rows).all()
            or not np.isfinite([p0, v0, e0, mass_amu, tolerance_ev]).all()
            or min(v0, mass_amu, tolerance_ev) <= 0 or min(rows[:,1]) <= 0):
        raise ValueError("Require finite state points, positive volume, mass and tolerance.")
    p, v, energy = rows.T
    residual = energy-e0+.5*(p+p0)*(v-v0)/EV_PER_ANGSTROM_CUBED_TO_GPA
    accepted = (abs(residual) <= tolerance_ev) & (p > p0) & (v < v0)
    compression = 1-v/v0
    us = np.full(len(v), np.nan)
    rho0 = mass_amu*atomic_mass/(v0*1e-30)
    us[accepted] = np.sqrt((p[accepted]-p0)*1e9/(rho0*compression[accepted]))
    speed = None
    if front_time_ps is not None or front_a is not None:
        t, x = np.asarray(front_time_ps, float), np.asarray(front_a, float)
        if (t.ndim != 1 or x.shape != t.shape or len(t) < 3 or not np.isfinite([t,x]).all()
                or np.any(np.diff(t) <= 0)):
            raise ValueError("Use increasing time and matching unwrapped front positions.")
        speed = float(np.polyfit(t, x, 1)[0]*100)
    return dict(residual_ev=residual, accepted=accepted, us_m_s=us, up_m_s=us*compression,
                front_m_s=speed)
