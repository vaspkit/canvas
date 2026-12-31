"""Configurational-bias growth for an explicitly defined finite fragment model."""

import numpy as np
from scipy.special import logsumexp


def grow_chain(stages, choices, kt_ev, rng, *, retrace=None):
    """Grow or reversibly retrace one chain on a discrete conformer tree.

    choices(prefix) yields incremental energies in eV relative to the
    same parent fragment, one per branch in a fixed order. The target uses counting
    measure on conformations. At each stage sample one branch from the
    full support with weight exp(-delta_U/kT). The ratio of Rosenbluth
    products new/old corrects the regrowth move. No implicit fragment-energy decomposition
    for a molecular ML model is assumed.
    """
    if type(stages) is not int or stages < 1 or not 0 < kt_ev < np.inf:
        raise ValueError("Require a positive stage count and thermal energy")
    if retrace is not None and len(retrace) != stages:
        raise ValueError("Retracing requires one branch per stage")
    prefix = []
    energy, log_weight = 0., 0.
    for i in range(stages):
        table = np.asarray(list(choices(tuple(prefix))), float)
        if table.ndim != 1 or not table.size or not np.isfinite(table).all():
            raise ValueError("Invalid discrete fragment support")
        weights = -table/kt_ev
        norm = logsumexp(weights)
        k = (int(rng.choice(len(table), p=np.exp(weights-norm)))
             if retrace is None else retrace[i])
        if not isinstance(k, (int, np.integer)) or not 0 <= k < len(table):
            raise ValueError("Original fragment absent from the reverse support")
        prefix.append(int(k))
        log_weight += norm
        energy += table[k]
    return dict(branches=prefix, energy_ev=energy, log_rosenbluth=log_weight,
                log_proposal=-energy/kt_ev-log_weight)


def chain_exchange(stages, choices, kt_ev, rng, count, activity_volume, *, delete=None):
    """Propose a chain insertion or retrace a deletion with equal move priors.

    Use the same environment without this chain for both choices callbacks.
    The reference site is uniform in V. Deletion chooses uniformly among N.
    The discrete conformations have counting measure.
    """
    if (type(count) is not int or count < int(delete is not None)
            or not 0 < activity_volume < np.inf):
        raise ValueError("Invalid occupancy or dimensionless activity times volume.")
    row = grow_chain(stages, choices, kt_ev, rng, retrace=delete)
    n = count if delete is not None else count+1
    ratio = np.log(activity_volume)-np.log(n)+row["log_rosenbluth"]
    if delete is not None:
        ratio = -ratio
    row.update(log_ratio=ratio, accepted=bool(rng.random() < np.exp(min(0., ratio))),
               move="delete" if delete is not None else "insert")
    return row


def chain_ensemble(increments_ev, kt_ev, activity_volume, steps, burn_in, seed):
    """Sample an ideal gas of labelled conformers by insertion and deletion.

    Entry rows give the incremental energies (eV) of the children of one
    prefix. Every branch has counting measure and must reach the same depth.
    The independent-chain limit has mean count z V Z_internal. Retrace each
    selected deletion against the identical environment. The null move at
    N = 0 keeps the proposal probabilities symmetric.
    """
    table = {}
    for entry in increments_ev:
        prefix = tuple(entry["prefix"])
        energy = np.asarray(entry["energies_ev"], float)
        if (prefix in table or any(type(x) is not int or x < 0 for x in prefix)
                or energy.ndim != 1 or not energy.size or not np.isfinite(energy).all()):
            raise ValueError("Require unique prefix rows and finite child energies.")
        table[prefix] = energy
    if (not table or not 0 < kt_ev < np.inf or not 0 < activity_volume < np.inf
            or type(steps) is not int or type(burn_in) is not int
            or not 0 <= burn_in < steps):
        raise ValueError("Require a nonempty tree and a positive sampling interval.")
    depth = max(map(len, table))+1
    expected = {()}
    for prefix, row in table.items():
        if len(prefix)+1 < depth:
            expected.update(prefix+(i,) for i in range(len(row)))
    if set(table) != expected:
        raise ValueError("Invalid parent or an incomplete conformer tree.")
    rng = np.random.default_rng(seed)
    chains, counts, energies = [], [], []
    total = 0.
    accepted = [0, 0]
    for step in range(steps):
        deletion = rng.random() < .5
        if not deletion or chains:
            if deletion:
                index = rng.integers(len(chains))
            trial = chain_exchange(
                depth, table.__getitem__, kt_ev, rng, len(chains), activity_volume,
                delete=chains[index] if deletion else None,
            )
            if trial["accepted"]:
                accepted[int(deletion)] += 1
                if deletion:
                    chains.pop(index)
                    total -= trial["energy_ev"]
                else:
                    chains.append(trial["branches"])
                    total += trial["energy_ev"]
        if step >= burn_in:
            counts.append(len(chains))
            energies.append(total)
    return dict(seed=seed, count=counts, energy_ev=energies, accepted=accepted,
                mean_count=np.mean(counts), mean_energy_ev=np.mean(energies),
                scope="independent_discrete_chains")
