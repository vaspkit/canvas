"""Passive phonon dielectric spectra, planar optics and clamped-axis derivatives."""

import numpy as np
from scipy.constants import c

from .lattice import dielectric_partition


def dielectric_spectrum(response, frequency_thz, damping_thz, *, damping_source):
    """Harmonic polar modes at fixed strain, using exp(-i 2 pi f t)."""
    dielectric_partition(response)
    f = np.asarray(frequency_thz, float)
    optical = ~np.asarray(response["translation"], bool)
    nu = np.asarray(response["gamma_thz"], float)[optical]
    damping = np.broadcast_to(np.asarray(damping_thz, float), nu.shape)
    if (f.ndim != 1 or not len(f) or not np.isfinite(f).all() or np.any(f < 0)
            or np.any(np.diff(f) <= 0) or np.any(damping <= 0)
            or not np.isfinite(damping).all() or not str(damping_source or "").strip()):
        raise ValueError("Supply increasing nonnegative THz, positive damping and its source.")
    modes = np.asarray(response["mode_dielectric"], float)[optical]
    electronic = np.asarray(response["dielectric_clamped"], float)
    if (not np.allclose(modes, modes.transpose(0, 2, 1), atol=1e-9)
            or np.linalg.eigvalsh(modes).min() < -1e-8
            or not np.allclose(electronic, electronic.T, atol=1e-9)
            or np.linalg.eigvalsh(electronic).min() <= 0):
        raise ValueError("Passive reciprocal electronic and oscillator tensors required.")
    static = electronic + modes.sum(axis=0)
    if not np.allclose(static, response["dielectric_static"], atol=1e-8, rtol=1e-8):
        raise ValueError("Oscillators do not recover the recorded static limit.")
    x = f[:, None]
    weights = nu**2 / (nu**2 - x**2 - 1j*x*damping)
    ionic = np.einsum("fs,sij->fij", weights, modes)
    return dict(frequency_thz=f, ionic=ionic, electronic=electronic, total=electronic+ionic,
                static=static, damping_thz=damping, damping_source=damping_source,
                source="harmonic polar modes at fixed strain")


def planar_optics(spectrum, exterior_relative, angle_deg):
    """s and p reflection and bound p-wave dispersion at a (001) uniaxial surface."""
    f = np.asarray(spectrum["frequency_thz"], float)
    eps = np.asarray(spectrum["total"], complex)
    if (not np.isfinite([exterior_relative, angle_deg]).all() or exterior_relative <= 0
            or not 0 <= angle_deg < 90 or eps.shape != (len(f), 3, 3)
            or not np.isfinite(eps).all()):
        raise ValueError("Supply a positive lossless exterior and incidence below grazing.")
    a, b = eps[:, 0, 0], eps[:, 2, 2]
    if (not np.allclose(eps, np.column_stack([a, a, b])[:, :, None]*np.eye(3),
                        atol=1e-7, rtol=1e-6)
            or np.any(a.imag < -1e-9) or np.any(b.imag < -1e-9) or np.any(abs(b) < 1e-12)):
        raise ValueError("Require passive uniaxial principal axes, surface normal z.")
    d = exterior_relative
    theta = np.radians(angle_deg)
    parallel2 = d*np.sin(theta)**2
    kz = np.sqrt(d)*np.cos(theta)
    ordinary = np.sqrt(a-parallel2)
    extraordinary = np.sqrt(a*(1-parallel2/b))
    extraordinary = np.where(extraordinary.imag < 0, -extraordinary, extraordinary)
    rs = (kz-ordinary)/(kz+ordinary)
    rp = (a*kz-d*extraordinary)/(a*kz+d*extraordinary)
    # Test the unsquared boundary condition as well as both evanescent roots.
    denom = a*b - d*d
    valid = (abs(denom) > 1e-12) & (f > 0) & (abs(a) > 1e-12)
    q = np.sqrt(np.divide(d*b*(a-d), denom, out=np.zeros_like(a), where=valid))
    kd, km = np.sqrt(q*q-d), np.sqrt(a*(q*q/b-1))
    residual = kd*a + km*d
    valid &= ((kd.real > 1e-10) & (km.real > 1e-10) & (q.imag >= 0)
              & (q.real > np.sqrt(d)) & (abs(residual) < 1e-7*(1+abs(kd*a))))
    wave = 2*np.pi*f*1e12/c*q
    return dict(reflectance_s=abs(rs)**2, reflectance_p=abs(rp)**2, bound=valid,
                wavevector_per_m=np.ma.masked_array(wave, mask=~valid),
                angle_deg=angle_deg, exterior_relative=d,
                damping_source=spectrum["damping_source"])


def optical_derivative(plus, minus, step, *, control, frequency_thz, boundary, source):
    """Differentiate complex optical epsilon and its inverse in one Cartesian frame."""
    a, b = (np.asarray(x, complex) for x in (plus, minus))
    n = {"field_v_m": 3, "engineering_strain": 6}.get(control)
    if (not n or a.shape != (n, 3, 3) or b.shape != a.shape
            or not np.isfinite([a, b]).all() or not np.isfinite([step, frequency_thz]).all()
            or step <= 0 or frequency_thz <= 0 or not source
            or boundary not in ("clamped", "relaxed")):
        raise ValueError("Use matched paired optical tensors, source, frequency and boundary.")
    return dict(d_epsilon=(a-b)/(2*step), d_inverse=(np.linalg.inv(a)-np.linalg.inv(b))/(2*step),
                units="m/V" if n == 3 else "dimensionless", control=control,
                frequency_thz=frequency_thz, boundary=boundary, source=source)


def curvature_response(curvature_per_m, polarization, homogeneous, *, dimension, thickness_m,
                       gradient_axis, reference_plane, boundary):
    """Central odd curvature response after subtracting matched homogeneous controls."""
    k, p, uniform = [np.asarray(x,float) for x in (curvature_per_m,polarization,homogeneous)]
    if (k.ndim!=1 or not k.size or p.shape!=(len(k),2,3) or uniform.shape!=p.shape
            or np.any(k<=0) or not np.isfinite(k).all() or not np.isfinite([p,uniform]).all()
            or dimension not in (2,3) or not reference_plane or not boundary
            or not np.isfinite(thickness_m) or thickness_m<=0 or gradient_axis not in ("x","y","z")):
        raise ValueError("Supply signed controls, positive magnitudes and an explicit geometry.")
    diff = p-uniform
    return dict(coefficient=(diff[:,1]-diff[:,0])/(2*k[:,None]),
                even_residual=.5*(diff[:,0]+diff[:,1]), curvature_per_m=k,
                unit="C" if dimension==2 else "C/m", dimension=dimension,
                gradient_axis=gradient_axis, reference_plane=reference_plane,
                thickness_m=thickness_m, boundary=boundary)


def flexoelectric_tensor(gradient_per_m, polarization, homogeneous, surface, *,
                         thickness_m, boundary, held_out):
    """Solve P_i - P_i(uniform) - P_i(surface) = mu_ijk d_k eta_j.

    Inputs are independent bulk-equivalent polarizations (C/m²) measured at
    the same thickness and electrical boundary. Use engineering strain order
    xx, yy, zz, yz, xz, xy and Cartesian gradient axes. No missing surface
    term or rank deficiency is silently absorbed into the fitted tensor.
    """
    g, p, base, faces = [np.asarray(x, float) for x in (
        gradient_per_m, polarization, homogeneous, surface)]
    check = np.asarray(held_out)
    if (g.ndim != 3 or g.shape[1:] != (6, 3) or p.shape != (len(g), 3)
            or base.shape != p.shape or faces.shape != p.shape
            or check.dtype != bool or check.shape != (len(g),) or not check.any()
            or check.all() or not boundary or thickness_m <= 0
            or not all(np.isfinite(x).all() for x in (g, p, base, faces, thickness_m))):
        raise ValueError("Supply a 3D strain-gradient series with matched controls.")
    x = g.reshape(len(g), 18)
    y = p - base - faces
    c, _, rank, sv = np.linalg.lstsq(x[~check], y[~check], rcond=None)
    if rank != 18:
        raise ValueError("Gradient controls do not span all 18 components.")
    return dict(mu_c_m=c.T.reshape(3, 6, 3), condition=sv[0]/sv[-1],
                residual_c_m2=x @ c-y, held_out=check, thickness_m=thickness_m,
                boundary=boundary, uniform_c_m2=base, surface_c_m2=faces)
