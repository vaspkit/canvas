"""Fixed-end strings in Euclidean coordinates with explicit path sampling."""

import numpy as np
from scipy.special import logsumexp

from canvas.constants import KB_EV_PER_KELVIN


def redistribute(points, density=None):
    """Equal increments of ∫ρ ds using constant positive segment densities."""
    q = np.asarray(points, float)
    if q.ndim != 2 or not np.isfinite(q).all() or len(q) < 3:
        raise ValueError("Require at least three finite images")
    arc = np.linalg.norm(np.diff(q, axis=0), axis=1)
    if density is not None:
        weights = np.asarray(density, float)
        if weights.shape != arc.shape:
            raise ValueError("Provide one density per segment")
        arc *= weights
    if np.any(arc <= 0) or not np.isfinite(arc).all():
        raise ValueError("Collapsed segment or invalid density")
    distance = np.r_[0., np.cumsum(arc)]
    target = np.linspace(0., distance[-1], len(q))
    return np.column_stack([np.interp(target, distance, x) for x in q.T])


class NormalSampler:
    """Importance quadrature on a Cartesian string's normal hyperplane.

    Use independent Gaussian pairs with opposite displacements. Reuse the
    same draws during relaxation so step noise does not mimic convergence.
    Check multiple seeds and widths separately. Poorly sampled secondary
    basins cannot be detected by the weight diagnostic alone.
    """

    def __init__(self, pairs, width_A, seed):
        if type(pairs) is not int or pairs < 32:
            raise ValueError("Require at least 32 independent pairs")
        if not np.isfinite(width_A) or width_A <= 0:
            raise ValueError("Require a positive finite width in Å")
        if type(seed) is not int or seed < 0:
            raise ValueError("Require a nonnegative integer seed")
        self.pairs = pairs
        self.width = width_A
        self.seed = seed

    def slice(self, x, t, evaluate, kt):
        """Return mean normal offset (Å), free energy (eV) and pair ESS."""
        # Project ambient iid N(0,σ²) vectors to obtain an isotropic
        # (d-1)-dimensional proposal without constructing a moving basis.
        rng = np.random.default_rng(self.seed)
        z = rng.normal(size=(self.pairs, len(x)))
        z -= (z @ t)[:, None]*t
        delta = self.width*np.vstack((z, -z))
        energy = np.array([evaluate(x+dr)[0] for dr in delta])
        # w = exp(-U/kT)/p(delta), using 1 Å as reference length.
        logw = .5*np.sum((delta/self.width)**2, axis=1) - energy/kt
        if not np.isfinite(logw).all():
            raise ValueError("Nonfinite importance weight")
        total = logsumexp(logw)
        weights = np.exp(logw-total)
        pair_weights = weights.reshape(2, self.pairs).sum(axis=0)
        ess = 1./(pair_weights @ pair_weights)
        if ess < max(16, .1*self.pairs):
            raise ValueError("Insufficient effective normal samples")
        norm = (len(x)-1)*np.log(np.sqrt(2*np.pi)*self.width)
        return weights @ delta, -kt*(total+norm-np.log(len(delta))), float(ess)


def solve_string(points, evaluate, *, step, tolerance, max_iters, adaptive=0.,
                 temperature=None, offsets=None):
    """Relax a fixed-end path, returning images and residual history.

    evaluate(x) returns energy (eV) and force (eV/Å) at a vector x in Å.
    At zero temperature use normal force descent with step in Å²/eV.
    At positive T use NormalSampler for Cartesian dimension >= 2, or
    2D normal-line conditional means with 0 < step <= 1,
    an odd symmetric uniform offset grid in Å and a single channel per slice.
    Reject truncated Boltzmann tails. The normal-slice free energies use a
    reference length of 1 Å. Overlapping folds invalidate the approximation.
    Tolerance is in eV/Å or Å, respectively. This is not an MD integrator.
    """
    q = redistribute(points)
    thermal = temperature is not None
    if (not np.isfinite([step, tolerance, adaptive]).all()
            or min(step, tolerance) <= 0 or adaptive < 0
            or type(max_iters) is not int or max_iters < 1):
        raise ValueError("Invalid string controls")
    sampled = isinstance(offsets, NormalSampler)
    if sampled:
        if (not thermal or not np.isfinite(temperature) or temperature <= 0
                or step > 1 or q.shape[1] < 2):
            raise ValueError("Require positive T, at least 2 axes and step <= 1")
        kt = KB_EV_PER_KELVIN*temperature
        counts = np.empty(len(q))
    elif thermal:
        r = np.asarray(offsets, float)
        if (not np.isfinite(temperature) or temperature <= 0 or step > 1
                or q.shape[1] != 2 or r.ndim != 1 or len(r) < 5 or len(r)%2 != 1
                or not np.isfinite(r).all() or not np.allclose(r, -r[::-1])
                or r[1] <= r[0] or not np.allclose(np.diff(r), r[1]-r[0])):
            raise ValueError("Require 2D images and symmetric uniform slice offsets")
        kt = KB_EV_PER_KELVIN*temperature
    history = []
    spacing_errors = []
    for iteration in range(max_iters+1):
        tangent = np.gradient(q, axis=0)
        norm = np.linalg.norm(tangent, axis=1)
        if np.any(norm == 0):
            raise ValueError("Undefined tangent at a reversal")
        tangent /= norm[:, None]
        residual = np.zeros_like(q)
        profile = np.empty(len(q))
        for i, (x, t) in enumerate(zip(q, tangent)):
            if sampled:
                residual[i], profile[i], counts[i] = offsets.slice(x, t, evaluate, kt)
            elif thermal:
                normal = np.array([-t[1], t[0]])
                energy = np.array([evaluate(x+d*normal)[0] for d in r])
                logw = -energy/kt
                if max(logw[0], logw[-1]) > logw.max()-20:
                    raise ValueError("Normal slice too short to resolve both tails")
                logw[[0, -1]] -= np.log(2.)
                logz = logsumexp(logw)
                profile[i] = -kt*(logz+np.log(r[1]-r[0]))
                residual[i] = normal*(r @ np.exp(logw-logz))
            else:
                profile[i], force = evaluate(x.copy())
                residual[i] = force - np.dot(force, t)*t
        if not np.isfinite(profile).all() or not np.isfinite(residual).all():
            raise ValueError("Nonfinite string energy or residual")
        error = np.linalg.norm(residual[1:-1], axis=1).max()
        history.append(float(error))
        # Increase segment density near the high-energy part of the path.
        heights = .5*(profile[:-1]+profile[1:])
        density = np.ones_like(heights)
        if adaptive and np.ptp(heights) > 0:
            density += adaptive*(heights-heights.min())/np.ptp(heights)
        # Even a straight MEP has zero normal force before its nodes have
        # reached equal increments of weighted arclength. Check this residual
        # separately (dimensionless), not against a force threshold.
        lengths = density*np.linalg.norm(np.diff(q, axis=0), axis=1)
        spacing = float(np.max(abs(lengths/lengths.mean()-1)))
        spacing_errors.append(spacing)
        converged = error <= tolerance and (not adaptive or spacing <= 1e-6)
        if converged or iteration == max_iters:
            break
        q[1:-1] += step*residual[1:-1]
        q = redistribute(q, density)
    result = dict(converged=bool(converged), images_A=q.tolist(),
                relative_spacing_error=spacing_errors,
                profile_eV=profile.tolist(), residual=history,
                residual_unit="Å" if thermal else "eV/Å", temperature_K=temperature)
    if sampled:
        result.update(effective_samples=counts.tolist(), seed=offsets.seed,
                      pairs=offsets.pairs, width_A=offsets.width)
    return result


def search_strings(starts, evaluate, *, duplicate_tol, **controls):
    """Optimize directed strings with shared endpoints and rank distinct MEPs.

    Compare ordered Cartesian points after uniform arclength resampling
    (maximum Euclidean distance in Å). Do not permute atom labels, wrap
    winding paths or identify symmetry-related channels. Use the lowest
    sampled forward barrier in each group. Preserve unconverged attempts.
    """
    paths = [np.asarray(path, float) for path in starts]
    if not paths or not np.isfinite(duplicate_tol) or duplicate_tol < 0:
        raise ValueError("Supply initial paths and a nonnegative distance tolerance")
    reference = paths[0]
    if reference.ndim != 2 or len(reference) < 3:
        raise ValueError("Supply at least three images")
    for path in paths:
        if path.shape != reference.shape or not np.array_equal(
                path[[0, -1]], reference[[0, -1]]):
            raise ValueError("Initial paths must share endpoints and image counts")
    results = [solve_string(path, evaluate, **controls) for path in paths]
    ranked = []
    for i, result in enumerate(results):
        if result["converged"]:
            e = result["profile_eV"]
            ranked.append((max(e)-e[0], i))
    groups = []
    representatives = []
    for barrier, index in sorted(ranked):
        images = redistribute(results[index]["images_A"])
        for prior, group in zip(representatives, groups):
            if np.linalg.norm(images-prior, axis=1).max() <= duplicate_tol:
                group["members"].append(index)
                break
        else:
            representatives.append(images)
            groups.append(dict(index=index, members=[index], barrier_eV=barrier))
    return dict(attempts=results, ranked=groups)
