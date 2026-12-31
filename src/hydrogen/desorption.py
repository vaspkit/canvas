"""Linear temperature ramp in a finite, noninteracting hydrogen trap pool."""
import numpy as np
from scipy.integrate import solve_ivp

from canvas.constants import BOLTZMANN_CONSTANT_EV_K


def thermal_desorption(temperature_k, *, heating_k_s, initial, capacities,
                        release_ev, release_hz, escape_ev, escape_hz, recapture_hz):
    """Evolve trap amounts, mobile H and cumulative surface escape.

    initial holds mobile H first followed by the initial trapped amounts.
    The surface is a first-order irreversible sink.
    """
    t = np.asarray(temperature_k, float)
    start, n, barrier, prefactor, capture = [
        np.asarray(a, float) for a in (initial, capacities, release_ev, release_hz, recapture_hz)]
    if (t.ndim != 1 or len(t)<3 or np.any(t <= 0) or np.any(np.diff(t)<=0)
            or n.ndim != 1 or not n.size or np.any(n<=0) or start.shape != (len(n)+1,)
            or not all(a.shape == n.shape for a in (barrier, prefactor, capture))
            or any(not np.isfinite(a).all() or np.any(a<0) for a in
                   (t, start, n, barrier, prefactor, capture))
            or np.any(start[1:]>n) or np.any(prefactor<=0.) or start.sum()<=0.
            or not 0 < heating_k_s < np.inf or not 0 <= escape_ev < np.inf
            or not 0 < escape_hz < np.inf):
        raise ValueError("Check positive temperatures, capacities, rates and initial populations")

    def rhs(temp, y):
        kt = BOLTZMANN_CONSTANT_EV_K*temp
        trapped = y[1:-1]
        release = prefactor*np.exp(-barrier/kt)*trapped
        recapture = capture*y[0]*(1.-trapped/n)
        escape = escape_hz*np.exp(-escape_ev/kt)*y[0]
        net = release-recapture
        return np.r_[net.sum()-escape, -net, escape]/heating_k_s

    out = solve_ivp(rhs, (t[0],t[-1]), np.r_[start,0.], t_eval=t, method="BDF",
                    atol=1.e-12, rtol=1.e-10)
    if (not out.success or np.min(out.y) < -1.e-7 or
            not np.allclose(out.y.sum(0),start.sum(),rtol=1.e-7,atol=1.e-9)):
        raise RuntimeError("Desorption integration failed the inventory check")
    rate = escape_hz*np.exp(-escape_ev/(BOLTZMANN_CONSTANT_EV_K*t))*out.y[0]
    i = int(rate.argmax())
    return dict(temperature_k=t, heating_k_s=heating_k_s, mobile=out.y[0], trapped=out.y[1:-1].T,
                escaped=out.y[-1], atoms_per_s=rate,
                peak_k=float(t[i]) if 0 < i < len(t)-1 else None)


def slab_release(temperature_k, mobile, *, spacing_a, diffusion_a2_s,
                 diffusion_barrier_ev, heating_k_s, escape_hz, escape_ev):
    """One-dimensional hydrogen escape from the two faces of a finite slab.

    Each entry is H per equal-volume slice (not density). Nearest-neighbour
    flux in H/s is D(T)(n_i - n_{i+1})/dz². The two outer bins lose H at
    the same activated rate. No trapping or bulk sources in this transport
    limit. Integrate in temperature using dt = dT / heating_k_s.
    """
    t, start = np.asarray(temperature_k, float), np.asarray(mobile, float)
    if (t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0) or t[0] <= 0
            or start.ndim != 1 or len(start) < 2 or start.sum() <= 0.
            or np.min(start) < 0. or not np.isfinite(start).all()
            or not np.isfinite(t).all()
            or any(not 0 < x < np.inf for x in (spacing_a, heating_k_s))
            or any(not 0 <= x < np.inf for x in (
                diffusion_a2_s, diffusion_barrier_ev, escape_hz, escape_ev))):
        raise ValueError("Use a positive ramp, finite rates and a populated slab")

    def escape(x):
        return escape_hz*np.exp(-escape_ev/(BOLTZMANN_CONSTANT_EV_K*x))

    def rhs(temp, y):
        factor = np.exp(-diffusion_barrier_ev/(BOLTZMANN_CONSTANT_EV_K*temp))
        flux = -np.diff(y[:-1])*diffusion_a2_s*factor/spacing_a**2
        left, right = escape(temp)*y[[0, -2]]
        return np.r_[-np.diff(np.r_[-left, flux, right]), left+right]/heating_k_s

    out = solve_ivp(rhs, (t[0], t[-1]), np.r_[start, 0.], t_eval=t,
                    method="BDF", atol=1.e-12, rtol=1.e-10)
    if (not out.success or np.min(out.y) < -1.e-8
            or not np.allclose(out.y.sum(0), start.sum(), rtol=1.e-8, atol=1.e-10)):
        raise RuntimeError("Hydrogen inventory or diffusion integration failed")
    return dict(mobile=out.y[:-1].T, escaped=out.y[-1],
                atoms_per_s=escape(t)*(out.y[0]+out.y[-2]))


def apparent_release_energy(heating_k_s, peak_k):
    """Kissinger slope of ln(β/Tp²) vs 1/Tp at matched coverage and kinetics."""
    rates = np.asarray(heating_k_s, float)
    peaks = np.asarray(peak_k, float)
    if (rates.ndim != 1 or rates.shape != peaks.shape or len(rates) < 3
            or len(set(rates)) < 3 or len(set(peaks)) < 3
            or not np.isfinite([rates, peaks]).all()
            or np.any(rates <= 0.) or np.any(peaks <= 0.)):
        raise ValueError("Use three or more distinct heating rates and peak positions")
    from scipy.stats import linregress

    result = linregress(1/peaks, np.log(rates/peaks**2))
    return dict(apparent_ev=-BOLTZMANN_CONSTANT_EV_K*result.slope,
                stderr_ev=BOLTZMANN_CONSTANT_EV_K*result.stderr, r2=result.rvalue**2)
