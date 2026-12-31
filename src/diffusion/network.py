"""Reversible periodic transport with site exclusion and explicit images."""

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN
from canvas.defect.kinetics import _components
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.mc.kmc import sample_log_rates

from .checkpoint import restore_walk, seal_walk, walk_contract


def periodic_components(site_count, paths, lattice):
    """Compute the winding subspace of each geometric component, including isolates."""
    cell = np.asarray(lattice, float)
    if (type(site_count) is not int or site_count < 1 or cell.shape != (3, 3)
            or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3):
        raise ValueError("Use a positive site count and an invertible row lattice.")
    graph = {i: [] for i in range(site_count)}
    for edge in paths:
        i, j = edge["start"] - 1, edge["end"] - 1
        shift = np.asarray(edge["translation"])
        if (not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                    for v in (edge["start"], edge["end"]))
                or i not in graph or j not in graph or shift.shape != (3,)
                or shift.dtype.kind not in "iu"):
            raise ValueError("Invalid one-based path endpoints or integer translation.")
        graph[i].append((j, shift, None))
        graph[j].append((i, -shift, None))
    return _components(graph, cell)


def network(host, sites, p):
    """Require a conservative barrier difference on every closed walk."""
    kt = KB_EV_PER_KELVIN * p["temperature_k"]
    if not np.isfinite(kt) or kt <= 0:
        raise ValueError("Invalid temperature")
    graph = {i: [] for i in range(len(sites))}
    seen = set()
    for row in p["hops"]:
        if len(row) != 8:
            raise ValueError("Each reversible hop needs both barriers and a prefactor")
        i, j, a, b, c, forward, reverse, nu = row
        if (not np.isfinite(row).all() or any(type(x) != int for x in row[:5])
                or min(forward, reverse) < 0 or nu <= 0):
            raise ValueError("Invalid site indices, barriers or prefactor")
        shift = np.array([a, b, c])
        if (shift[~np.asarray(host.pbc, bool)] != 0).any():
            raise ValueError("Hop crosses an open boundary")
        for u, v, offset, barrier, de in (
                (i-1, j-1, shift, forward, forward-reverse),
                (j-1, i-1, -shift, reverse, reverse-forward)):
            key = (u, v, *offset)
            if key in seen or u not in graph or v not in graph:
                raise ValueError("Duplicate or invalid periodic hop")
            seen.add(key)
            graph[u].append((v, offset, (np.log(nu)-barrier/kt, de)))
    components = _components(graph, host.lattice)
    if len(components) != 1:
        raise ValueError("Disconnected sites, supply all reversible hops")
    energy = {0: 0.}
    stack = [0]
    while stack:
        i = stack.pop()
        for j, _, (_, de) in graph[i]:
            target = energy[i]+de
            if j not in energy:
                energy[j] = target
                stack.append(j)
            elif abs(energy[j]-target) > 1e-8:
                raise ValueError("Barrier cycle violates detailed balance")
    return graph, components[0], [energy[i] for i in range(len(sites))]


def walk(host, sites, graph, p, identity):
    """Return event rows [time_s, particle, site, dx_A, dy_A, dz_A]."""
    ids = p["occupied"]
    if (not ids or any(type(i) != int or i-1 not in graph for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid initial occupation")
    positions = [i-1 for i in ids]
    rng = np.random.default_rng(p["random_seed"])
    rows = []
    contract = walk_contract(host, sites, p)
    if p["resume_calc"]:
        saved = load_checkpoint(p["checkpoint_file"])
        if not saved:
            raise ValueError("Missing KMC checkpoint")
        positions, rows = restore_walk(saved, identity, contract, rng)
    clock = rows[-1][0] if rows else 0.
    for step in range(len(rows), p["kmc_steps"]):
        events = [(k, j, shift, rate)
                  for k, i in enumerate(positions)
                  for j, shift, (rate, _) in graph[i]
                  if j == i or j not in positions]
        if not events:
            raise ValueError("Site exclusion blocks all events")
        (k, j, shift, _), dt = sample_log_rates(events, [e[-1] for e in events], rng)
        if not np.isfinite(clock+dt) or clock+dt <= clock:
            raise ArithmeticError("Residence time outside clock precision")
        clock += dt
        dr = (sites[j]-sites[positions[k]]+shift) @ host.lattice
        positions[k] = j
        rows.append([clock, k+1, j+1, *dr.tolist()])
        if (step+1) % 1000 == 0 or step+1 == p["kmc_steps"]:
            record = dict(calculation_identity=identity, positions=positions,
                          rows=rows, rng=rng.bit_generator.state)
            atomic_dump_json(seal_walk(contract, record), p["checkpoint_file"])
    return rows


def describe(host, sites, levels, params):
    """Resolve one-based explicit hops into reversible edges at fixed T.

    Each translated bond is listed once. Multiplicity stays one even for
    symmetry-related copies. The Boltzmann weights apply to a single tracer,
    not the joint equilibrium of an exclusion process with many particles.
    """
    temperature = params["temperature_k"]
    kt = KB_EV_PER_KELVIN * temperature
    energies = np.asarray(levels)
    weights = np.exp(-(energies - energies.min()) / kt)
    weights /= weights.sum()
    nodes = [
        dict(site_id=i+1, site_energy_eV=e, tracer_probability=w)
        for i, (e, w) in enumerate(zip(levels, weights.tolist()))
    ]
    edges = []
    for number, row in enumerate(params["hops"], 1):
        i, j, *_, ef, er, nu = row
        shift = row[2:5]
        dr = (sites[j-1] - sites[i-1] + shift) @ host.lattice
        edge = dict(initial_site=i, final_site=j, translation=list(shift),
                    displacement_A=dr.tolist(), saddle_id=number,
                    barrier_forward_eV=ef, barrier_reverse_eV=er,
                    attempt_frequency_Hz=nu, multiplicity=1,
                    temperature_K=temperature)
        for direction, barrier in (("forward", ef), ("reverse", er)):
            log_rate = float(np.log(nu) - barrier / kt)
            edge["log_rate_" + direction] = log_rate
            with np.errstate(under="ignore"):
                rate = float(np.exp(log_rate))
            edge["rate_" + direction + "_s_inv"] = rate or None
        edges.append(edge)
    return dict(nodes=nodes, edges=edges)



def dilute_master_equation(host, sites, graph, probabilities):
    """Solve the periodic single-tracer cell problem in Å and seconds.

    For row generator Q, drift b_i = sum k_ij d_ij and stationary weights p,
    Q u = -b with p u = 0. The compensated increments d_ij + u_j - u_i
    form a martingale. Their half quadratic variation rate gives D.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    n = len(sites)
    p = np.asarray(probabilities, float)
    drift = np.zeros((n, 3))
    rows, cols, values, edges = [], [], [], []
    for i in graph:
        for j, shift, (log_rate, _) in graph[i]:
            rate = float(np.exp(log_rate))
            if not 0 < rate < np.inf:
                raise ValueError("Master equation requires representable positive rates.")
            dx = (sites[j] - sites[i] + shift) @ host.lattice
            drift[i] += rate*dx
            rows.extend([i, i])
            cols.extend([j, i])
            values.extend([rate, -rate])
            edges.append((i, j, rate, dx))
    generator = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    # Pin the first corrector to zero, then shift to the stationary gauge.
    u = np.zeros_like(drift)
    if n > 1:
        u[1:] = spsolve(-generator[1:, 1:], drift[1:])
        u -= p @ u
    residual = np.max(np.abs(generator @ u + drift))
    if (not np.isfinite(residual) or residual > 1e-9*max(np.max(abs(drift)), 1e-30)):
        raise ArithmeticError("Unresolved master-equation corrector.")
    tensor = np.zeros((3, 3))
    for i, j, rate, dx in edges:
        corrected = dx + u[j] - u[i]
        tensor += p[i]*rate*np.outer(corrected, corrected)
    return dict(stationary_probabilities=p.tolist(), corrector_A=u.tolist(),
                residual_A_s=float(residual), tensor_m2_s=(.5e-20*tensor).tolist(),
                scope="single_tracer_dilute_limit")
