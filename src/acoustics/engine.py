"""Quasistatic bulk waves and subsonic traction-free half-space modes."""

import numpy as np
from scipy.constants import epsilon_0
from scipy.optimize import brentq

from canvas.soec.directional import DirectionalElasticity, _unit


def _surface(material, n, depth, bulk_limit, exterior, short):
    """Find a zero of the least mechanical impedance eigenvalue.

    The solid occupies positive depth. A partial wave has wave vector
    k*(n+p*depth) so Im(p)>0 represents decay. The electric variable has
    been scaled to keep all four columns on comparable numerical scales.
    """
    def block(u, v):
        return np.einsum("ijkl,j,l->ik", material, u, v)

    a, b, c = block(depth, depth), block(depth, n), block(n, n)
    coupling = np.linalg.solve(a, b+b.T)
    mass = np.diag([1., 1., 1., 0.])

    def secular(v, details=False):
        companion = np.block([[np.zeros((4, 4)), np.eye(4)],
                              [np.linalg.solve(a, v*v*mass-c), -coupling]])
        roots, basis = np.linalg.eig(companion)
        ok = roots.imag > 1e-8
        if ok.sum() != 4:
            return None
        u = basis[:4, ok]
        if np.linalg.cond(u) > 1e9:
            return None
        traction = b @ u + a @ basis[4:, ok]
        z = -1j * np.linalg.solve(u.T, traction.T).T
        if np.linalg.norm(z-z.conj().T) > 1e-7*np.linalg.norm(z):
            return None
        z = (z+z.conj().T)/2
        z[3, 3] -= exterior
        mech = z[:3, :3].copy()
        if not short:
            mech -= z[:3, 3:] @ z[3:, :3] / z[3, 3]
        values, vectors = np.linalg.eigh(mech)
        if not details:
            return values[0]
        pol = vectors[:, 0]
        phi = 0. if short else -(z[3, :3] @ pol)/z[3, 3]
        state = np.r_[pol, phi]
        residual = z @ state
        if short:
            residual[3] = phi
        return dict(speed_m_s=float(v), depth_decay_over_k=sorted(roots[ok].imag.tolist()),
                    normalized_boundary_residual=float(np.linalg.norm(residual)/np.linalg.norm(z)),
                    polarization_real=pol.real.tolist(), polarization_imag=pol.imag.tolist())

    # Search only on the decaying branch. Refine the approach to a bulk cutoff.
    left, f_left = 0.2*bulk_limit, None
    for right in np.linspace(left, bulk_limit*(1-1e-9), 65):
        f_right = secular(right)
        if f_right is None and f_left is not None:
            high = right
            for _ in range(25):
                right = (high+left)/2
                f_right = secular(right)
                if f_right is None:
                    high = right
                elif f_right <= 0:
                    break
                else:
                    left, f_left = right, f_right
        if f_right is None:
            break
        if f_left is not None and f_left > 0 >= f_right:
            try:
                root = brentq(secular, left, right)
            except (TypeError, ValueError):
                break
            mode = secular(root, True)
            if mode and mode["normalized_boundary_residual"] <= 1e-7:
                return mode
            break
        left, f_left = right, f_right
    return None


def acoustic_waves(data):
    """Solve the bulk Christoffel problem and optional homogeneous half-space."""
    rho = float(data["density_kg_m3"])
    model = DirectionalElasticity(data["stiffness_gpa"], density_si=rho)
    piezo = np.asarray(data["piezo_c_m2"], float)
    eps = np.asarray(data["permittivity_relative"], float)*epsilon_0
    if (model.dim != 3 or piezo.shape != (3, 6) or eps.shape != (3, 3)
            or not np.isfinite(piezo).all() or not np.isfinite(eps).all()
            or not np.allclose(eps, eps.T, atol=1e-19, rtol=1e-9)
            or np.linalg.eigvalsh(eps).min() <= 0):
        raise ValueError("Use 3D stiffness, [3,6] piezoelectric and stable dielectric tensors.")
    scale = np.sqrt(np.max(abs(model.c))*1e9 / np.max(eps))
    e = piezo[:, [[0, 5, 4], [5, 1, 3], [4, 3, 2]]]
    mat = np.zeros((4, 3, 4, 3))
    mat[:3, :, :3, :] = model.c*1e9
    mat[3, :, :3, :] = scale*e
    mat[:3, :, 3, :] = scale*e.transpose(1, 2, 0)
    mat[3, :, 3, :] = -scale**2*eps
    mat /= rho
    rows = []
    for cut in data["cuts"]:
        n = _unit(cut["direction"], 3)
        if n.ndim != 1:
            raise ValueError("Supply one propagation direction per cut.")
        v, u, _ = model.christoffel(n)
        g = np.einsum("jik,j,k->i", e, n, n)
        acoustic = u.T @ np.diag(v*v) @ u + np.outer(g, g)/(rho*(n @ eps @ n))
        squares, vectors = np.linalg.eigh(acoustic)
        speed = np.sqrt(squares)
        row = dict(direction=n.tolist(), fixed_e_speed_m_s=v.tolist(),
                   open_speed_m_s=speed.tolist(), slowness_s_m=(1/speed).tolist(),
                   impedance_kg_m2_s=(rho*speed).tolist(), polarization=vectors.T.tolist())
        if "inward_normal" in cut:
            z = _unit(cut["inward_normal"], 3)
            if z.ndim != 1 or abs(n @ z) > 1e-9:
                raise ValueError("The propagation direction must be in the surface.")
            exterior = float(cut["exterior_permittivity_relative"])
            if not np.isfinite(exterior) or exterior <= 0:
                raise ValueError("Supply a positive exterior permittivity.")
            modes = [_surface(mat, n, z, speed[0], exterior*epsilon_0*scale**2/rho, short)
                     for short in (True, False)]
            row.update(inward_normal=z.tolist(), exterior_permittivity_relative=exterior,
                       short_surface=modes[0], open_surface=modes[1],
                       surface_status="decaying" if all(modes) else "unresolved_or_leaky",
                       effective_k2=(2*(1-modes[0]["speed_m_s"]/modes[1]["speed_m_s"])
                                     if all(modes) else None))
        rows.append(row)
    if not rows:
        raise ValueError("Supply at least one cut.")
    return dict(cuts=rows, density_kg_m3=rho, source=data.get("source"),
                coupling_definition="2*(v_open-v_short)/v_open")


def temperature_coefficient(temperature_k, speed_m_s):
    """Compute (dv/dT)/v for one tracked branch over a single phase."""
    t, v = map(lambda x: np.asarray(x, float), (temperature_k, speed_m_s))
    if (t.ndim != 1 or t.size < 3 or v.shape != t.shape or np.any(np.diff(t) <= 0)
            or np.any(t < 0) or np.any(v <= 0) or not np.isfinite([t, v]).all()):
        raise ValueError("Match three or more finite temperatures and positive speeds.")
    return np.gradient(v, t, edge_order=2)/v


def run_acoustics(params=None):
    """Read the offline input and publish JSON with its source checksum."""
    from canvas.io.config_paths import check_output_path, overwrite_enabled
    from canvas.io.json_files import atomic_write, digest_file, read_json
    from .schema import resolve_acoustics_params

    p = resolve_acoustics_params(params)
    file = p["acoustic_file"]
    path = check_output_path(str(p.get("output_prefix", "canvas"))+"_acoustics.json", [file])
    if path.exists() and not overwrite_enabled(p):
        raise FileExistsError(path)
    result = acoustic_waves(read_json(file))
    result["source_sha256"] = digest_file(file)
    from canvas.io.plot_runtime import automatic_plot

    atomic_write(path, result)
    if automatic_plot(p):
        from .plotter import plot_acoustics

        plot_acoustics(result, **p)
    return result
