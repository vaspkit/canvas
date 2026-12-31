"""Lossless isotropic layered shear-horizontal waves and radiation."""

import numpy as np
from scipy.optimize import brentq, root

from canvas.core.response_fit import finite_array


def layered_sh(substrate, layers, wavelength_m, speeds_m_s, *, electrode_kg_m2=0., pole_guesses_m_s=()):
    """Evaluate the outgoing SH secular function at real phase speeds.

    Layers run from surface to substrate, with density_kg_m3, shear_gpa
    and thickness_m. The substrate is semi-infinite. With exp(i k x-i wt)
    and z into the substrate, q=sqrt(rho v^2/mu-1) has Im q >= 0 and
    Re q >= 0. Propagating solutions carry power into the substrate.
    Only bracketed decaying roots are reported as bound modes. Radiating
    samples describe the driven response. Optional [Re(v), Im(v)] seeds
    follow the outgoing sheet into Im(v)<0 at fixed real wavenumber.
    These poles describe temporal leakage, not spatial attenuation.
    """
    v = finite_array(speeds_m_s, 1)
    if (len(v) < 2 or v[0] <= 0 or np.any(np.diff(v) <= 0)
            or not 0 < wavelength_m < np.inf or not 0 <= electrode_kg_m2 < np.inf):
        raise ValueError("Require positive wavelength, increasing speeds and mass >= 0")
    k = 2*np.pi/wavelength_m

    def medium(m):
        rho, mu = m["density_kg_m3"], m["shear_gpa"]*1e9
        if not 0 < rho < np.inf or not 0 < mu < np.inf:
            raise ValueError("Density and shear modulus must be positive")
        return mu, np.sqrt(mu/rho)

    mu, vs = medium(substrate)
    stack = []
    for layer in layers:
        h = layer["thickness_m"]
        if not 0 < h < np.inf:
            raise ValueError("Thickness must be positive")
        stack.append((*medium(layer), k*h))

    def secular(speed):
        q = np.sqrt(complex((speed/vs)**2-1))
        # State [u, traction/(k mu_sub)]. Propagate upwards, removing
        # positive exponential factors before they can overflow.
        state = np.array([1., 1j*q])
        for shear, cs, depth in reversed(stack):
            p = np.sqrt(complex((speed/cs)**2-1))
            phase = depth*p
            if phase.real == 0 and phase.imag > 1:
                tail = np.exp(-2*phase.imag)
                c, s = (1+tail)/2, .5j*(1-tail)/p
            else:
                c, s = np.cos(phase), depth*np.sinc(phase/np.pi)
            state = np.array([[c, -s*mu/shear],
                              [p*p*s*shear/mu, c]]) @ state
            state /= np.linalg.norm(state)
        u, traction = state
        # A rigidly attached thin sheet requires tau=-m_s omega^2 u.
        return traction + electrode_kg_m2*k*speed**2/mu*u, q

    values, q = np.asarray([secular(speed) for speed in v]).T
    roots = []
    for a, b, fa, fb in zip(v, v[1:], values.real, values.real[1:]):
        if a >= vs:
            break
        if b >= vs:
            b = np.nextafter(vs, 0.)
            fb = secular(b)[0].real
        if fa == 0:
            roots.append(a)
        elif fa*fb < 0:
            roots.append(brentq(lambda x: secular(x)[0].real, a, b))
    if v[-1] < vs and values[-1].real == 0:
        roots.append(v[-1])
    # Time-average normal power per squared substrate displacement
    # = omega k mu Re(q)/2. Evanescent displacement has zero net flux.
    poles = []
    for guess in pole_guesses_m_s:
        real, imag = finite_array(guess, 1)
        if real <= vs or imag >= 0:
            raise ValueError("Start radiative poles above the substrate speed, Im v < 0")

        def residual(pair):
            value = secular(complex(*pair))[0]
            return [value.real, value.imag]

        fit = root(residual, [real, imag], tol=1e-11)
        speed = complex(*fit.x)
        if (not fit.success or speed.real <= vs or speed.imag >= 0
                or abs(secular(speed)[0]) > 1e-9):
            raise ValueError("No resolved outgoing pole near the supplied guess")
        if not any(abs(entry["speed_m_s"]-speed) < 1e-6 for entry in poles):
            poles.append(dict(speed_m_s=speed, decay_rate_s=-k*speed.imag))
    return dict(speeds_m_s=v, bound_m_s=roots, secular=values, leaky=poles,
                decay_per_m=k*q.imag, substrate_speed_m_s=vs,
                radiation_w_m4=.5*k*k*v*mu*q.real)
