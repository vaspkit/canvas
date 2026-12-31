"""Small fixed-cell reverse Monte Carlo with measured and held-out profiles."""

import numpy as np

from canvas.core.geometry import minimum_image

from .engine import powder_peaks


def debye_cluster(cartesian_a, q_inv_a, scattering_lengths_fm, *, occupancies=None):
    """Orientationally averaged nuclear intensity of one *finite* cluster.

    For independent occupations p_i and real coherent lengths b_i (fm), use
    I(Q) = sum_i p_i b_i² + 2 sum_{i<j} p_i p_j b_i b_j sinc(Q r_ij).
    The sinc here is sin(x)/x. Coordinates in angstrom are unwrapped and
    Q is a wave number in rad/angstrom. No periodic images or background.
    """
    xyz = np.asarray(cartesian_a, float)
    q = np.asarray(q_inv_a, float)
    b = np.asarray(scattering_lengths_fm, float)
    p = np.ones_like(b) if occupancies is None else np.asarray(occupancies, float)
    if (q.ndim != 1 or not len(q) or q[0] < 0 or np.any(np.diff(q) <= 0)
            or b.ndim != 1 or not len(b) or xyz.shape != (len(b), 3)
            or p.shape != b.shape or np.any((p < 0) | (p > 1))
            or not all(np.isfinite(x).all() for x in (xyz, q, b, p))):
        raise ValueError("Supply ordered Q>=0, real lengths and site probabilities.")
    intensity = np.full_like(q, p @ (b*b))
    w = p*b
    for i in range(len(xyz)-1):
        r = np.linalg.norm(xyz[i+1:]-xyz[i], axis=1)
        intensity += 2*w[i]*(np.sinc(np.outer(q/np.pi, r)) @ w[i+1:])
    return dict(q_inv_a=q, intensity_fm2=intensity)


def predict_profile(struct, target):
    """Compute broadened powder peaks, periodic g(r) or a finite cluster."""
    if target["kind"] == "debye":
        b = [target["lengths_fm"][s] for s in struct.elements]
        result = debye_cluster(struct.cartesian_coords, target["q_inv_a"], b,
                               occupancies=target.get("occupancies"))
        return result["q_inv_a"], result["intensity_fm2"]
    if target["kind"]=="rdf":
        from canvas.md.structural import compute_rdf

        ids = np.arange(struct.num_atoms)
        return compute_rdf(struct.cartesian_coords[None], struct.lattice[None],
                           list(struct.elements), ids, ids, r_max=target["r_max_a"],
                           n_bins=target["bins"], stride=1)
    if target["kind"]!="xrd":
        raise ValueError("Supported profiles are xrd, debye and rdf.")
    angles = np.asarray(target["angles_deg"], float)
    sigma = target["sigma_deg"]
    if (angles.ndim!=1 or not len(angles) or not np.isfinite(angles).all()
            or np.any(np.diff(angles)<=0) or angles[0]<0
            or sigma<=0 or not np.isfinite(sigma)):
        raise ValueError("Supply a finite increasing angle grid and positive width.")
    pattern = powder_peaks(struct, target["diffraction"])
    if pattern["geometry_only"] or not pattern["peaks"]:
        raise ValueError("Supply weighted scattering data and a nonempty diffraction window.")
    if angles[-1]>pattern["two_theta_max_deg"]:
        raise ValueError("Extend the diffraction cutoff past the measured window.")
    intensity = np.zeros_like(angles)
    for row in pattern["peaks"]:
        delta = (angles-row["two_theta_deg"])/sigma
        intensity += row["relative_intensity"]*np.exp(-.5*delta**2)
    return angles, intensity


def reverse_monte_carlo(starts, targets, *, steps, seed, move_a, minimum_a,
                        potential=None, energy_weight_per_ev=0., coordination_cutoff_a=None,
                        exchange_sites=False):
    """Return candidate structures and held-out residuals.

    For exchange_sites=True the fractional sites are fixed. Uniform unlike
    pairs have the same proposal probability after swapping since counts
    are conserved. The sampled site fractions count every post-step state,
    including rejections. These are finite-chain diagnostics, not a unique
    reconstruction or thermodynamic equilibrium probabilities.
    """
    if type(exchange_sites) is not bool or (exchange_sites and move_a != 0):
        raise ValueError("Fixed-site swaps require exchange_sites=True and move_a=0")
    if (not starts or not targets or type(steps) is not int or steps<1
            or type(seed) is not int or seed<0 or minimum_a<=0 or (not exchange_sites and move_a<=0)
            or not np.isfinite([move_a,minimum_a,energy_weight_per_ev]).all()
            or energy_weight_per_ev<0 or bool(energy_weight_per_ev)!=(potential is not None)):
        raise ValueError("Supply starting cells, positive lengths, seed, and matched energy weight.")
    if coordination_cutoff_a is not None:
        # Ensure one nearest image per site under any lattice skew.
        h = 1/np.linalg.norm(np.linalg.inv(starts[0].lattice), axis=0)
        if not 0 < coordination_cutoff_a < h.min()/2:
            raise ValueError("Use a positive cutoff below half the smallest cell height.")
    sources = [r["source"] for r in targets]
    if any(not s for s in sources) or len(set(sources))!=len(sources):
        raise ValueError("Use independent data sources. Do not count transformed copies twice.")
    if all(t["held_out"] for t in targets):
        raise ValueError("Require a training profile.")
    for row in targets:
        y,err = [np.asarray(row[k],float) for k in ("observed","uncertainty")]
        if (y.ndim!=1 or not len(y) or err.shape!=y.shape or np.any(err<=0)
                or not np.isfinite([y,err]).all() or row["weight"]<=0
                or not np.isfinite(row["weight"]) or type(row["held_out"]) is not bool):
            raise ValueError("Require finite observations, positive per-bin errors and weights.")

    def evaluate(cell, report=False):
        delta = cell.cartesian_coords
        i,j = np.triu_indices(cell.num_atoms,1)
        nearest = minimum_image(delta[i]-delta[j],cell.lattice)
        if np.any(np.linalg.norm(nearest,axis=1)<minimum_a):
            return None
        energy = 0. if potential is None else float(potential.compute(cell,False,False)[0])
        cost = energy*energy_weight_per_ev
        profiles = {}
        for row in targets:
            if row["held_out"] and not report:
                continue
            axis,predicted = predict_profile(cell,row)
            if len(predicted)!=len(row["observed"]):
                raise ValueError("Prediction length must match observations.")
            residual = (predicted-row["observed"])/row["uncertainty"]
            chi2 = float(residual @ residual)
            if not row["held_out"]:
                cost += row["weight"]*chi2
            if report:
                profiles[row["source"]] = dict(chi2=chi2, weight=row["weight"], axis=axis,
                                               held_out=row["held_out"], prediction=predicted)
        if not np.isfinite(cost):
            raise ValueError("Non-finite objective.")
        return dict(cost=cost, energy_ev=energy if potential is not None else None,
                    profiles=profiles)

    rows = []
    for start, rng_seed in zip(starts,np.random.SeedSequence(seed).spawn(len(starts))):
        if (not all(start.pbc) or start.num_atoms<2 or not start.selective_mask.all()
                or not np.allclose(start.lattice,starts[0].lattice)
                or sorted(start.elements)!=sorted(starts[0].elements)):
            raise ValueError("Supply fully periodic, unconstrained starts at fixed cell and formula.")
        cell = start.copy()
        first = evaluate(cell)
        if first is None:
            raise ValueError("Starting cell violates the minimum intersite separation.")
        rng = np.random.default_rng(rng_seed)
        best, best_cost, current = cell, first["cost"], first["cost"]
        accepted = 0
        if exchange_sites:
            from canvas.core.structure import Structure

            labels = sorted(set(cell.elements))
            if len(labels) < 2:
                raise ValueError("Site exchange needs at least two distinct elements")
            occupancy = np.zeros((cell.num_atoms, len(labels)), dtype=np.int64)
            names = np.asarray(labels)
        for _ in range(steps):
            if exchange_sites:
                species = list(cell.elements)
                while True:
                    a, b = rng.integers(cell.num_atoms, size=2)
                    if species[a] != species[b]:
                        break
                species[a], species[b] = species[b], species[a]
                trial = Structure(cell.lattice, species, cell.frac_coords, pbc=cell.pbc)
            else:
                trial = cell.copy()
                positions = trial.cartesian_coords.copy()
                positions[rng.integers(trial.num_atoms)] += rng.normal(size=3)*move_a
                trial.cartesian_coords = positions
            proposal = evaluate(trial)
            if proposal is None:
                continue
            cost = proposal["cost"]
            if cost<=current or rng.random()<np.exp(-.5*(cost-current)):
                accepted += 1
                cell, current = trial,cost
                if cost<best_cost:
                    best,best_cost = cell,cost
            if exchange_sites:
                occupancy += np.asarray(cell.elements)[:, None] == names
        record = dict(structure=best, initial_cost=first["cost"], accepted=accepted,
                      **evaluate(best, report=True))
        if exchange_sites:
            record.update(species=labels, site_fractions=occupancy/steps)
        if coordination_cutoff_a is not None:
            xyz = best.cartesian_coords
            i, j = np.triu_indices(best.num_atoms, 1)
            dist = minimum_image(xyz[i] - xyz[j], best.lattice)
            keep = np.linalg.norm(dist, axis=1) <= coordination_cutoff_a
            cn = np.bincount(np.r_[i[keep], j[keep]], minlength=len(xyz))
            record["coordination_histogram"] = np.bincount(cn)
            record["coordination"] = cn
        rows.append(record)
    return dict(candidates=rows, energy_weight_per_ev=energy_weight_per_ev,
                minimum_a=minimum_a, steps=steps, seed=seed, move_a=move_a,
                coordination_cutoff_a=coordination_cutoff_a)
