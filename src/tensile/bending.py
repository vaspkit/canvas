"""Signed cylindrical bending of ribbons and paired energy-density fits."""
import numpy as np


def bend_ribbon(structure, curvature_a_inv, *, axis, center):
    """Rotate about an in-plane cylinder axis through the reference mid-surface."""
    k = float(curvature_a_inv)
    origin = np.asarray(center, float)
    v = np.asarray(axis, float)
    if (v.shape != (3,) or origin.shape != (3,) or not np.isfinite([v, origin]).all()
            or not np.linalg.norm(v[:2]) or abs(v[2]) > 1e-12 or not np.isfinite(k)):
        raise ValueError("Use a finite center and a nonzero in-plane axis")
    v = v / np.linalg.norm(v)
    if any(np.linalg.norm(np.cross(row, v)) > 1e-8
           for row, periodic in zip(structure.lattice, structure.pbc) if periodic):
        raise ValueError("Only the ribbon axis may remain periodic")
    u = np.cross(v, [0., 0., 1.])
    xyz = structure.cartesian_coords - origin
    x, z = xyz @ u, xyz[:, 2]
    if np.max(abs(k*x)) >= np.pi or np.max(k*z) >= 1:
        raise ValueError("Curvature folds the ribbon or reverses a layer")
    angle = k*x
    flat = x*np.sinc(angle/np.pi)
    rotated = np.outer(xyz @ v, v) + np.outer(flat - z*np.sin(angle), u)
    rotated[:, 2] = .5*k*x*x*np.sinc(angle/(2*np.pi))**2 + z*np.cos(angle)
    result = structure.copy()
    result.cartesian_coords = origin + rotated
    result.info["curvature_a_inv"] = k
    result.info["bending_axis"] = v.tolist()
    return result


def bending_rigidity(curvatures, energies_ev, *, area_a2, membrane_ev):
    """Return per-radius and joint quadratic estimates using reference area."""
    k, e, membrane = [np.asarray(x, float) for x in (curvatures, energies_ev, membrane_ev)]
    if (k.ndim != 1 or e.shape != k.shape or membrane.shape != k.shape
            or len(k) < 3 or not np.isfinite([k, e, membrane]).all()
            or not 0 < area_a2 < np.inf or len(set(k)) != len(k)
            or 0. not in k or set(k) != set(-k)):
        raise ValueError("Provide distinct paired signed curvatures, zero and positive area")
    energy = (e-membrane)/area_a2
    energy -= energy[k == 0][0]
    pos = np.sort(k[k > 0])
    table = dict(zip(k, energy))
    plus, minus = (np.array([table[x] for x in grid]) for grid in (pos, -pos))
    return dict(rigidity_ev=float((pos**2 @ (plus+minus))/(pos**4).sum()),
                curvature_a_inv=pos.tolist(), paired_ev=((plus+minus)/pos**2).tolist(),
                odd_ev_a2=((plus-minus)/2).tolist(), membrane_ev=membrane.tolist())
