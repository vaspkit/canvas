"""One-dimensional periodic instanton on a symmetric double well.

Collocation solves the imaginary-time boundary value problem, not real-time
dynamics. The action is relative to the well minimum. The WKB thermal
rate assumes a smooth energy distribution, one channel and a harmonic
reactant well. It is not a coherent splitting or a uniform crossover rate.
"""

import numpy as np
from scipy.integrate import simpson, solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2, HBAR_EV_S


def periodic_orbit(params, kt):
    """Return one fundamental orbit sampled at P distinct imaginary times."""
    curve = np.asarray(params["potential_curve"], float)
    count = params["beads"]
    mass = params["anchor_mass_amu"] * AMU_TO_EV_FS2_PER_ANG2
    if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 7
            or not np.isfinite(curve).all() or np.any(np.diff(curve[:, 0]) <= 0)
            or not np.isfinite(mass) or mass <= 0):
        raise ValueError("Require ordered [Å, eV] samples and positive mass in amu")
    if type(count) is not int or count < 8 or count % 4:
        raise ValueError("Use a multiple of four with at least eight beads")
    x, energy = curve.T
    center = .5*(x[0]+x[-1])
    if (not np.allclose(x-center, center-x[::-1], atol=1e-10, rtol=0)
            or not np.allclose(energy, energy[::-1], atol=1e-10, rtol=0)):
        raise ValueError("Require reflection symmetry of coordinates and energies")
    potential = CubicSpline(x, energy, extrapolate=False)
    gradient = potential.derivative()
    roots = gradient.roots(extrapolate=False)
    # At a spline knot both adjacent polynomials can report the same
    # stationary point, displaced by a few floating-point ulps. Preserve
    # distinct extrema and reject flat intervals (NaN roots).
    if len(roots) > 1 and np.isfinite(roots).all():
        tol = 8 * np.finfo(float).eps * max(abs(x[0]), abs(x[-1]))
        duplicate = ((np.diff(roots) <= tol)
                     & (potential(roots[:-1], 2) * potential(roots[1:], 2) > 0))
        roots = roots[np.r_[True, ~duplicate]]
    if (len(roots) != 3 or not x[0] < roots[0] < center < roots[2] < x[-1]
            or potential(center, 2) >= 0 or potential(roots[2], 2) <= 0):
        raise ValueError("Require two interior minima and one quadratic maximum")
    # Period = ℏ/(k_B T) in fs. The orbit shrinks to the barrier top
    # at the small-amplitude period 2π sqrt(m / |V''(x_top)|).
    hbar = HBAR_EV_S*1e15
    period = hbar/kt
    crossover = hbar*np.sqrt(-potential(center, 2)/mass)/(2*np.pi)
    if kt >= crossover:
        raise ValueError("No sub-crossover instanton at this temperature")
    quarter = period/4
    amplitude = roots[2]-center

    def rhs(t, y):
        # y[0] in Å, y[1] in Å/fs. In imaginary time m x'' = +dV/dx.
        return np.vstack((y[1], gradient(y[0])/mass))

    def boundary(left, right):
        return np.array([left[0]-center, right[1]])

    t = np.linspace(0., quarter, max(33, 1+count//4))
    omega = 2*np.pi/period
    start = amplitude*np.vstack((np.sin(omega*t), omega*np.cos(omega*t)))
    start[0] += center
    sol = solve_bvp(rhs, boundary, t, start, tol=1e-9, max_nodes=10000)
    if not sol.success:
        raise RuntimeError(f"Instanton collocation failed: {sol.message}")
    grid = np.linspace(0., quarter, max(1025, 2*count+1))
    q, v = sol.sol(grid)
    if (q[-1]-center <= 1e-7*amplitude or q[-1] >= roots[2]
            or np.min(v) < -1e-10 or not np.isfinite([q, v]).all()):
        raise RuntimeError("Collapsed, unresolved or nonfundamental orbit")
    kinetic = .5*mass*v**2
    relative = potential(q)-potential(roots[2])
    # S_E/ℏ = 4 ∫ (m v²/2 + V - V_min) dτ / ℏ on the first quarter.
    action = 4*simpson(kinetic+relative, x=grid)/hbar
    segment = sol.sol(np.linspace(0., quarter, count//4+1))[0]-center
    half = np.r_[segment, segment[-2:0:-1]]
    path = center+np.r_[half, -half]
    result = dict(
        coordinates_A=path.tolist(), period_fs=float(period),
        action_over_hbar=float(action), turning_point_A=float(q[-1]),
        energy_drift_eV=float(np.ptp(kinetic-relative)),
        crossover_K=float(params["temperature_k"]*crossover/kt),
    )

    # W(E) is the abbreviated action. At the saddle of the energy integral
    # W' = -period, S_E = W + period*E. Differentiate m q'' = V'(q)
    # w.r.t. E at fixed barrier crossing q(0). E = V(top) - m*v(0)^2/2.
    def variations(time, y):
        return y[1], potential(sol.sol(time)[0], 2)*y[0]/mass

    shift = solve_ivp(variations, (0., quarter), (0., -1./(mass*v[0])),
                      method="DOP853", rtol=1.e-9, atol=1.e-11,
                      max_step=quarter/256)
    acceleration = gradient(q[-1])/mass
    if not shift.success or acceleration >= 0:
        result.update(rate_status="unresolved_turning_derivative")
        return result
    # Differentiate v(period/4,E)=0. W'' = -d(period)/dE in fs/eV.
    curvature = 4*shift.y[1, -1]/acceleration
    if not np.isfinite(curvature) or curvature <= 0:
        result.update(rate_status="nonpositive_action_curvature")
        return result
    # k Q_r ≈ exp(-S_E/ℏ)/sqrt(2πℏ W'') (Richardson, instanton rate theory).
    # Q_r = 1/(2 sinh(u/2)), u = ℏω_min/(kT). Convert fs⁻¹ to s⁻¹.
    u = hbar*np.sqrt(potential(roots[0], 2)/mass)/kt
    log_pref = (np.log(1.e15) + .5*u + np.log(-np.expm1(-u))
                - .5*np.log(2*np.pi*hbar*curvature))
    energy = relative[-1]
    width = np.sqrt(hbar/curvature)
    # Report both boundary distances in Gaussian widths. Values of order
    # one indicate invalid infinite-limit quadrature near the well or top.
    margin = min(energy, relative[0]-energy)/width
    result.update(orbit_energy_eV=float(energy),
                  action_curvature_fs_per_eV=float(curvature),
                  boundary_distance_sigma=float(margin),
                  rate_status="asymptotic" if margin >= 3 else "boundary_sensitive",
                  log_rate_s_inv=float(log_pref-action),
                  prefactor_s_inv=float(np.exp(log_pref)) if log_pref < 709 else None)
    return result
