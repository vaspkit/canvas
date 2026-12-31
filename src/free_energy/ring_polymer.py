"""Imaginary-time equilibrium sampling for scalar and Cartesian systems."""

import numpy as np
from scipy.interpolate import CubicSpline

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2, HBAR_EV_S, KB_EV_PER_KELVIN


class RingPolymer:
    """Exact free-ring propagation on P cyclic beads, coordinates in Å."""

    def __init__(self, beads, mass, kt):
        if (type(beads) is not int or beads < 1 or not np.isfinite([mass, kt]).all()
                or min(mass, kt) <= 0):
            raise ValueError("Require positive bead count, mass (amu) and kT (eV)")
        self.mass = mass*AMU_TO_EV_FS2_PER_ANG2
        self.bead_kt = beads*kt
        # omega_j = 2 P kT sin(pi j/P)/hbar in radians per fs.
        self.omega = 2*self.bead_kt*np.sin(np.pi*np.arange(beads)/beads)/(HBAR_EV_S*1e15)
        self.x = np.zeros(beads)
        self.v = np.zeros(beads)

    def drift(self, dt):
        """Advance the cyclic harmonic springs. The centroid drifts freely."""
        phase = dt*self.omega
        c = np.cos(phase)
        s = dt*np.sinc(phase/np.pi)
        q, u = np.fft.fft(self.x), np.fft.fft(self.v)
        self.x = np.fft.ifft(c*q+s*u).real
        self.v = np.fft.ifft(c*u-s*self.omega**2*q).real


def sample_ring(p, kt):
    """BAOAB with an exact free-ring step and independent Langevin noise.

    Coordinates sample exp[-H_P/(P kT)]. Fictitious times are not physical
    transition times. No extrapolation outside the input energy curve.
    """
    table = np.asarray(p["potential_curve"], float)
    if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 4
            or not np.isfinite(table).all() or min(np.diff(table[:, 0])) <= 0):
        raise ValueError("Require ordered [x_A, energy_eV] samples")
    force = CubicSpline(*table.T, extrapolate=False).derivative()
    ring = RingPolymer(p["beads"], p["anchor_mass_amu"], kt)
    dt, gamma = p["ring_dt_fs"], p["ring_friction_fs_inv"]
    steps, burn = p["sampling_steps"], p["ring_burn_in"]
    if (not np.isfinite([dt, gamma]).all() or min(dt, gamma) <= 0
            or type(steps) is not int or steps < 1 or type(burn) is not int or burn < 0):
        raise ValueError("Invalid ring integrator parameters")
    rng = np.random.default_rng(p["sampling_seed"])
    ring.x.fill(table[np.argmin(table[:, 1]), 0])
    scale = np.sqrt(ring.bead_kt/ring.mass)
    ring.v = scale*rng.normal(size=len(ring.x))
    decay = np.exp(-gamma*dt)
    noise = scale*np.sqrt(-np.expm1(-2*gamma*dt))
    gradient = force(ring.x)
    samples = []
    centroid_virial = 0.
    for step in range(steps+burn):
        ring.v -= .5*dt*gradient/ring.mass
        ring.drift(dt/2)
        ring.v = decay*ring.v + noise*rng.normal(size=len(ring.x))
        ring.drift(dt/2)
        gradient = force(ring.x)
        if not np.isfinite(gradient).all():
            raise ValueError("A bead left the tabulated potential")
        ring.v -= .5*dt*gradient/ring.mass
        if step >= burn:
            samples.append([ring.x.mean(), np.mean(ring.x**2)])
            centroid_virial += .5*(kt+np.mean((ring.x-ring.x.mean())*gradient))
    return dict(mean_square_A2=float(np.mean(samples, axis=0)[1]),
                centroid_and_second_moment=np.asarray(samples).tolist(),
                centroid_virial_kinetic_ev=float(centroid_virial/steps),
                beads=len(ring.x), sampling_steps=steps, sampling_seed=p["sampling_seed"])


def sample_atoms(structure, potential, p):
    """Primitive fixed-cell PIMD for distinguishable nuclei with no exchange.

    Arrays use (atom, Cartesian axis, bead) so each last-axis FFT integrates
    a cyclic spring chain. Springs see unwrapped Å, forces see the cell PBC.
    This samples the zero-winding sector. No real-time dynamics is implied.
    The position second moment is about the laboratory origin, not an MSD
    versus lag. Use bound coordinates when interpreting this observable.
    """
    mass = np.asarray(structure.masses, float)[:, None, None]
    if (not structure.selective_mask.all() or not np.isfinite(mass).all()
            or np.any(mass <= 0)):
        raise ValueError("Require unconstrained atoms with positive finite masses")
    n = p["beads"]
    kt = p["temperature_k"] * KB_EV_PER_KELVIN
    ring = RingPolymer(n, 1., kt)
    ring.mass = mass * AMU_TO_EV_FS2_PER_ANG2
    ring.x = np.repeat(structure.cartesian_coords[..., None], n, axis=2)
    rng = np.random.default_rng(p["sampling_seed"])
    scale = np.sqrt(ring.bead_kt / ring.mass)
    ring.v = scale * rng.normal(size=ring.x.shape)
    dt = p["timestep_fs"]
    gamma = p["friction_per_fs"]
    decay = np.exp(-gamma*dt)
    noise = scale * np.sqrt(-np.expm1(-2*gamma*dt))
    images = [structure.copy() for _ in range(n)]

    def physical():
        force = np.empty_like(ring.x)
        total = 0.
        for j, image in enumerate(images):
            image.cartesian_coords = ring.x[:, :, j].copy()
            e, f, _ = potential.compute(image, compute_stress=False)
            if np.shape(f) != force.shape[:2] or not np.isfinite(f).all():
                raise ValueError("Invalid PIMD force array")
            force[:, :, j] = f
            total += e
        if not np.isfinite(total):
            raise ValueError("Nonfinite PIMD potential energy")
        return force / ring.mass, total / n

    acceleration, _ = physical()
    burn, steps = p["equilibration_steps"], p["sampling_steps"]
    second = np.zeros(ring.x.shape[:2])
    spread = np.zeros_like(second)
    mean_energy = 0.
    kinetic = np.zeros(len(structure.masses))
    for step in range(burn + steps):
        ring.v += .5*dt*acceleration
        ring.drift(.5*dt)
        ring.v = decay*ring.v + noise*rng.normal(size=ring.v.shape)
        ring.drift(.5*dt)
        acceleration, energy = physical()
        ring.v += .5*dt*acceleration
        if step >= burn:
            mean_energy += energy
            second += np.mean(ring.x**2, axis=2)
            spread += np.var(ring.x, axis=2)
            offset = ring.x-ring.x.mean(axis=2,keepdims=True)
            kinetic += .5*(3*kt-np.mean(offset*acceleration*ring.mass, axis=2).sum(1))
    return dict(beads=n, force_evaluations=n*(1+burn+steps),
                sampling_steps=steps, sampling_seed=p["sampling_seed"],
                temperature_K=p["temperature_k"], elements=list(structure.elements),
                mean_potential_eV=float(mean_energy/steps),
                centroid_virial_kinetic_ev_atom=(kinetic/steps).tolist(),
                mean_square_position_A2=(second/steps).tolist(),
                gyration_diagonal_A2=(spread/steps).tolist(),
                final_centroid_A=ring.x.mean(axis=2).tolist())


def isotope_fractionation(masses_amu, beads, kinetic_a_ev, kinetic_b_ev, temperature_k):
    """Integrate -<K> d ln(m) in each phase for a single substituted nucleus."""
    from scipy.integrate import trapezoid

    m, p = np.asarray(masses_amu,float), np.asarray(beads)
    a, b = np.asarray(kinetic_a_ev,float), np.asarray(kinetic_b_ev,float)
    if (m.ndim != 1 or len(m) < 2 or min(m) <= 0 or not np.isfinite(m).all()
            or np.any(np.diff(m) < 0) or p.ndim != 1 or p.dtype.kind not in "iu" or len(p) < 2
            or min(p) <= 0 or np.any(p[1:] <= p[:-1]) or not 0 < temperature_k < np.inf
            or a.shape != (len(p),len(m)) or b.shape != a.shape
            or not np.isfinite([a,b]).all() or min(a.min(),b.min()) <= 0):
        raise ValueError("Require ordered mass and bead grids with two kinetic-energy tables.")
    delta = -trapezoid(np.stack([a,b]),x=np.log(m),axis=2)
    log_alpha = (delta[1]-delta[0])/(temperature_k*KB_EV_PER_KELVIN)
    return dict(beads=p, delta_a_ev=delta[0], delta_b_ev=delta[1],
                log_alpha_a_over_b=log_alpha, bead_changes=np.diff(log_alpha))
