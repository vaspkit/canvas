"""Discrete local order on a mapped perovskite grid and periodic wall records."""

import numpy as np
from scipy.spatial.transform import Rotation


def polar_order(polarization_c_m2, positions_a, *, origin_a, boundary, q_grid):
    """Return uniform, modulated and toroidal moments on equal-volume cells.

    q_grid contains fractional reciprocal vectors of the parent grid. Use
    unwrapped positions relative to an explicit origin and a fixed image cut.
    A finite-q peak alone does not identify a thermodynamic phase.
    """
    p, r, origin, q = [np.asarray(a, float) for a in (
        polarization_c_m2, positions_a, origin_a, q_grid)]
    if (p.ndim != 4 or min(p.shape[:3]) < 1 or p.shape[-1] != 3 or r.shape != p.shape
            or origin.shape != (3,) or q.ndim != 2 or not len(q) or q.shape[1] != 3
            or boundary not in ("open", "periodic_fixed_cut")
            or not all(np.isfinite(a).all() for a in (p, r, origin, q))):
        raise ValueError("Match a finite grid of P and r, origin, boundary and q points.")
    if boundary == "periodic_fixed_cut" and not np.allclose(
            q*p.shape[:3], np.rint(q*p.shape[:3]), atol=1e-9, rtol=0):
        raise ValueError("Periodic order parameters require commensurate vectors.")
    ids = np.indices(p.shape[:3]).reshape(3, -1)
    phase = np.exp(-2j*np.pi*(q @ ids))
    # Intensive moment per cell, T = (1/2N) sum (r-origin) x P, C/m.
    mean = p.mean((0, 1, 2))
    torus = 5e-11*np.cross(r-origin, p).mean((0, 1, 2))
    return dict(mean_c_m2=mean, modulated_c_m2=phase @ p.reshape(-1, 3)/ids.shape[1],
                toroidal_c_m=torus, origin_a=origin, boundary=boundary, q_grid=q)


def octahedral_order(bonds_a, *, tolerance_rad):
    """Fit local rotations and classify coherent Glazer signs on a periodic grid.

    Use a common Cartesian parent frame with ligands (+x,-x,+y,-y,+z,-z)
    on each cell of an [nx,ny,nz] grid. Reflections and collapsed cages fail.
    Sign assignment requires equal amplitudes within tolerance and opposite
    transverse-neighbour rotations. Mixed patterns remain unresolved.
    """
    b = np.asarray(bonds_a, float)
    if (b.ndim != 5 or b.shape[-2:] != (6, 3) or min(b.shape[:3]) < 2
            or not np.isfinite(b).all() or not np.isfinite(tolerance_rad)
            or tolerance_rad <= 0):
        raise ValueError("Use periodic mapped octahedra with a positive tolerance.")
    axes = b[..., ::2, :] - b[..., 1::2, :]
    if np.any(np.linalg.det(axes) <= 0):
        raise ValueError("Invalid cage orientation or missing ligand pair.")
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    u, s, vh = np.linalg.svd(axes.swapaxes(-1, -2))
    if np.any(s < 1e-6):
        raise ValueError("Collapsed octahedral axis.")
    fitted = u @ vh
    w = Rotation.from_matrix(fitted.reshape(-1, 3, 3)).as_rotvec()
    w = w.reshape(*b.shape[:3], 3)
    signs = []
    magnitudes = []
    label = ""
    for a in range(3):
        v = w[..., a]
        amp = np.abs(v).mean()
        sign = "?"
        if abs(v).max() <= tolerance_rad:
            amp, sign = 0., "0"
        elif (amp > tolerance_rad and np.max(abs(abs(v)-amp)) <= tolerance_rad
              and all(abs(np.roll(v, 1, k) + v).max() <= tolerance_rad
                      for k in range(3) if k != a)):
            adjacent = np.roll(v, 1, a)
            if abs(adjacent - v).max() <= tolerance_rad:
                sign = "+"
            elif abs(adjacent + v).max() <= tolerance_rad:
                sign = "-"
        signs.append(sign)
        match = next((i for i, x in enumerate(magnitudes)
                      if abs(x-amp) <= tolerance_rad), len(magnitudes))
        if match == len(magnitudes):
            magnitudes.append(amp)
        label += "abc"[match] + sign
    return dict(rotation_rad=w, signs=signs, glazer=None if "?" in signs else label,
                max_axis_residual=float(abs(fitted-axes.swapaxes(-1, -2)).max()))


def wall_pinning(time_ps, centers_a, defect_a, period_a, *, radius_a, area_a2,
                 control_area_a2, constraint, control_constraint, control_centers_a):
    """Compare a tracked, unwrapped wall to a matched defect-free control.

    Report elapsed time in a defect shell via piecewise-linear trajectory
    interpolation. No pinning barrier, ageing rate or causal inference is
    extracted from a static contact. Use continuously labelled wall centers.
    """
    t, x, y = [np.asarray(v, float) for v in (time_ps, centers_a, control_centers_a)]
    if (t.ndim != 1 or len(t) < 2 or x.shape != t.shape or y.shape != t.shape
            or not np.isfinite([t, x, y]).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite([period_a, defect_a, radius_a, area_a2]).all()
            or not 0 < radius_a < period_a/2 or area_a2 <= 0
            or not np.isclose(area_a2, control_area_a2, rtol=1e-10, atol=0)
            or not constraint or constraint != control_constraint):
        raise ValueError("Match wall area, constraint, time base and periodic shell.")

    def track(z):
        offset = z-defect_a
        jump = np.diff(z)
        if np.any(abs(jump) >= period_a/2):
            raise ValueError("Unwrap centers and resolve every wall step.")
        d = offset - np.rint(offset/period_a)*period_a
        time = 0.
        for a, step, dt in zip(d[:-1], jump, np.diff(t)):
            if not step:
                time += dt*(abs(a) <= radius_a)
                continue
            left, right = sorted((a, a+step))
            for shift in (-period_a, 0., period_a):
                low = max(left, shift-radius_a)
                high = min(right, shift+radius_a)
                time += dt*max(0., high-low)/abs(step)
        return dict(distance_a=abs(d), residence_ps=time,
                    travel_a=z[-1]-z[0], contact=abs(d) <= radius_a)

    return dict(defect=track(x), control=track(y), time_ps=t,
                area_a2=area_a2, constraint=constraint, defect_a=defect_a)
