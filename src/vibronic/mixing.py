"""Franck-Condon progressions for two externally supplied harmonic wells."""

from math import comb

import numpy as np
from scipy.constants import atomic_mass, electron_volt, hbar


def _progression(matrix, displacement, limit):
    """Expand the excited ground state in ground-surface oscillator states.

    x is dimensionless in the ground basis. For the upper wavefunction
    exp[-(x-d).A.(x-d)/2], integrate the normalized Hermite generating
    function exp[sqrt(2)t.x-t.t/2] against both Gaussian states. Its
    exponent has linear term b and Hessian B. Differentiate once for
    each new state, dividing by sqrt(n_i+1) for normalized coefficients.
    """
    n = len(displacement)
    eye = np.eye(n)
    inverse = np.linalg.inv(matrix + eye)
    b = np.sqrt(2.)*(eye-inverse) @ displacement
    hessian = 2*inverse - eye
    log_weight = (n*np.log(2.) + .5*np.linalg.slogdet(matrix)[1]
                  - np.linalg.slogdet(matrix+eye)[1]
                  - displacement @ (eye-inverse) @ displacement)
    return _shells(b, hessian, log_weight, limit)


def _shells(b, hessian, log_weight, limit):
    """Generate normalized amplitudes up to a joint total excitation."""
    n = len(b)
    initial = (0,)*n
    amplitude = {initial: np.exp(log_weight/2)}
    frontier = [initial]
    for _ in range(limit):
        new = []
        for state in frontier:
            for i in range(n):
                # Maintain a unique construction order within each shell.
                if any(state[:i]):
                    break
                next_state = list(state)
                next_state[i] += 1
                value = b[i]*amplitude[state]
                for j, count in enumerate(state):
                    if count:
                        lower = list(state)
                        lower[j] -= 1
                        value += hessian[i, j]*np.sqrt(count)*amplitude[tuple(lower)]
                key = tuple(next_state)
                amplitude[key] = value/np.sqrt(next_state[i])
                new.append(key)
        frontier = new
    return np.array(list(amplitude)), np.square(list(amplitude.values()))


def _mapped_wells(data):
    """Calculate 0 K sticks for two mapped bases spanning the same internal space.

    Ground and excited mass-weighted modes have shape [mode,atom,xyz].
    The real orthogonal Duschinsky matrix J gives Q_e=J(Q_g-dQ) in
    sqrt(amu) angstrom. Retain nonpositive-energy and omitted weights.
    """
    g, e, other = data["ground"], data["excited"], data["excited_harmonic"]
    if (not all(x["source"] for x in (g, e, other))
            or not data["common_harmonic_source"] or not g["energy_reference"]
            or g["energy_reference"] != e["energy_reference"]
            or g["elements"] != e["elements"] or g["charge"] != e["charge"]
            or any(x["spin"] is None for x in (g, e))
            or type(data["include_zpe"]) is not bool):
        raise ValueError("Use mapped states with sources, spin and a common reference.")
    mass = np.asarray(data["masses_amu"], float)
    n = len(g["elements"])
    x, y = [np.asarray(record["positions_a"], float) for record in (g, e)]
    if (not n or mass.shape != (n,) or np.any(mass <= 0) or x.shape != (n, 3)
            or x.shape != y.shape or not all(np.isfinite(a).all() for a in (x, y, mass))):
        raise ValueError("Supply two aligned geometries and positive masses.")
    delta = y - x
    delta -= np.average(delta, weights=mass, axis=0)
    disp = (delta*np.sqrt(mass[:, None])).ravel()
    modes = len(data["frequencies_thz"])
    limit = other["max_total_quanta"]
    if (not modes or type(limit) is not int or limit < 1
            or comb(modes+limit, modes)*modes > 500000):
        raise ValueError("Supply a positive, small total-quantum cutoff.")

    def well(state):
        omega = 2*np.pi*1e12*np.asarray(state["frequencies_thz"], float)
        vectors = np.asarray(state["mass_weighted_modes"], float)
        if (vectors.shape != (modes, n, 3) or omega.shape != (modes,)
                or not np.isfinite(omega).all() or (omega <= 0).any()
                or not np.isfinite(vectors).all()):
            raise ValueError("Invalid harmonic basis.")
        basis = vectors.reshape(modes, -1)
        q = basis @ disp
        if (not np.allclose(basis @ basis.T, np.eye(modes), rtol=0, atol=1e-8)
                or not np.allclose(q @ basis, disp, rtol=0, atol=1e-8)):
            raise ValueError("Use orthonormal modes spanning the displacement.")
        return basis, omega, q*np.sqrt(atomic_mass)*1e-10

    low, w, q = well(data)
    upper, we, qe = well(other)
    rotation = upper @ low.T
    if not np.allclose(rotation @ rotation.T, np.eye(modes), atol=1e-8, rtol=0):
        raise ValueError("Both mode sets must span the same subspace.")
    # A=Omega_g^(-1/2) J.T Omega_e J Omega_g^(-1/2).
    transform = rotation / np.sqrt(w)
    a = (transform.T * we) @ transform
    return w, we, q, qe, rotation, a, limit


def mixed_emission(data):
    """Calculate the original zero-temperature mapped emission progression."""
    w, we, q, qe, rotation, a, limit = _mapped_wells(data)
    g, e, other = data["ground"], data["excited"], data["excited_harmonic"]
    states, weights = _progression(a, q*np.sqrt(w/hbar), limit)
    dz = .5*hbar*(we-w).sum()/electron_volt
    gap = e["minimum_ev"]-g["minimum_ev"]
    zpl = gap if data["include_zpe"] else gap+dz
    if not np.isfinite(zpl) or zpl <= 0:
        raise ValueError("A positive zero-phonon line is required.")
    photon = zpl - states @ (hbar*w/electron_volt)
    active = photon > 0
    rg = .5*np.sum((w*q)**2)/electron_volt
    re = .5*np.sum((we*qe)**2)/electron_volt
    s = np.linspace(0., 1., 101)
    return dict(source=[g["source"], e["source"]], harmonic_sources=[
                    data["common_harmonic_source"], other["source"]],
                charge=g["charge"], spin=[g["spin"], e["spin"]],
                energy_reference=g["energy_reference"], include_zpe=data["include_zpe"],
                zpe_difference_ev=float(dz), zpl_ev=float(zpl),
                duschinsky=rotation.tolist(), debye_waller=float(weights[0]),
                ground_relaxation_ev=float(rg), excited_relaxation_ev=float(re),
                stokes_ev=float(rg+re), vertical_emission_ev=float(zpl-rg),
                vertical_absorption_ev=float(zpl+re),
                coordinate_fraction=s.tolist(), ground_ev=(rg*s*s).tolist(),
                excited_ev=(zpl+re*(1-s)**2).tolist(),
                photon_ev=photon[active].tolist(), quanta=states[active].tolist(),
                weights=weights[active].tolist(),
                nonpositive_weight=float(weights[~active].sum()),
                omitted_tail=float(1.-weights.sum()))


def thermal_emission(data, temperature_k):
    """Thermal Franck-Condon sticks for two mapped harmonic surfaces.

    The joint cutoff applies to the sum of lower and upper quanta.
    Weights include exact excited-state Boltzmann probabilities. Report
    discarded mass, without reweighting the retained lines. The result
    excludes transition dipoles and the photon phase-space factor.
    """
    from scipy.constants import Boltzmann

    if not 0 <= temperature_k < np.inf:
        raise ValueError("Use a nonnegative absolute temperature")
    w, we, q, _, j, a, limit = _mapped_wells(data)
    n = len(w)
    if comb(2*n+limit, 2*n) * (2*n) > 500000:
        raise ValueError("Reduce the joint occupation cutoff or mode count")
    # y = L(x-d) relates dimensionless excited and ground coordinates.
    # Integrating the two Hermite generators gives Hessian 2 V G V.T-I
    # with V = [I; L], G = (I+L.T L)^(-1), in the joint generating field.
    eye = np.eye(n)
    transform = np.sqrt(we[:, None]/w) * j
    v = np.vstack((eye, transform))
    inv = np.linalg.inv(eye + a)
    d = q*np.sqrt(w/hbar)
    shift = inv @ d
    b = np.sqrt(2.)*np.concatenate((d-shift, -transform @ shift))
    log_w = (n*np.log(2.) + .5*np.linalg.slogdet(a)[1]
             - np.linalg.slogdet(eye+a)[1] - d @ (d-shift))
    states, weights = _shells(b, 2*v @ inv @ v.T - np.eye(2*n), log_w, limit)
    low, high = states[:, :n], states[:, n:]
    if temperature_k == 0:
        weights[np.any(high, axis=1)] = 0.
    else:
        x = hbar * we / (Boltzmann*temperature_k)
        weights *= np.exp(np.sum(np.log(-np.expm1(-x))) - high @ x)
    zpl = data["excited"]["minimum_ev"] - data["ground"]["minimum_ev"]
    if not data["include_zpe"]:
        zpl += .5*hbar*(we-w).sum()/electron_volt
    if not 0 < zpl < np.inf:
        raise ValueError("A positive zero-phonon line is required")
    energy = zpl + (high @ we - low @ w)*hbar/electron_volt
    keep = (energy > 0) & (weights > 0)
    return dict(zpl_ev=zpl, temperature_k=temperature_k, duschinsky=j,
                photon_ev=energy[keep], weights=weights[keep],
                upper_quanta=high[keep], lower_quanta=low[keep],
                nonpositive_weight=weights[energy <= 0].sum(),
                omitted_tail=1.-weights.sum())
