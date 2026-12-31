"""Grand-potential envelopes, adsorption references and droplet contours."""
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares

from .stress import J_M2


def surface_envelope(candidates, mu_range_ev, *, equivalent_faces):
    """Find the exact lower envelope of linear excesses per reference area.

    Each row supplies the excess at mu=0 after subtracting fixed references,
    the signed excess atom count of one open component and the surface area.
    """
    lo, hi = mu_range_ev
    if not np.isfinite([lo, hi]).all() or lo >= hi or not candidates:
        raise ValueError("Choose an ordered chemical potential range and nonempty candidates")
    lines = {}
    for row in candidates:
        area = row["area_a2"]
        name = row["name"]
        v = np.array([row["excess_ev"], -row["amount"]], float)
        if not 0 < area < np.inf or name in lines or not np.isfinite(v).all():
            raise ValueError("Require unique names, finite excesses and positive areas")
        lines[name] = v * J_M2 / area
    knots = {lo, hi}
    for u, v in combinations(lines.values(), 2):
        if u[1] != v[1]:
            crossing = (v[0]-u[0])/(u[1]-v[1])
            if lo < crossing < hi:
                knots.add(float(crossing))
    grid = sorted(knots)
    stable = []
    for left, right in zip(grid, grid[1:]):
        mid = .5*(left+right)
        scores = {k: float(v[0]+v[1]*mid) for k, v in lines.items()}
        names = sorted(k for k, val in scores.items() if val <= min(scores.values()) + 1.e-10)
        if stable and stable[-1]["names"] == names:
            stable[-1]["end_ev"] = right
            continue
        stable.append(dict(start_ev=left, end_ev=right, names=names))
    return dict(intervals=stable, pair_lines_j_m2={k:v.tolist() for k,v in lines.items()},
                single_face_lines_j_m2={k:(v/2).tolist() for k,v in lines.items()}
                if equivalent_faces else None)


def adsorption_states(clean_ev, states, *, area_a2, site_count, gas_ev=None, mu_range_ev=None):
    """Use a common clean slab and intact adsorbates at one face."""
    if (not 0 < area_a2 < np.inf or type(site_count) is not int or site_count <= 0
            or not np.isfinite(clean_ev) or (gas_ev is not None and not np.isfinite(gas_ev))):
        raise ValueError("Check clean and gas references, area and site count")
    lines = [dict(name="clean", amount=0, excess_ev=0., area_a2=area_a2)]
    rows = []
    for item in states:
        n = item["count"]
        if (type(n) is not int or n <= 0 or not item["status"] or
                not np.isfinite(item["energy_ev"])):
            raise ValueError("Require finite labeled candidates and positive adsorbate counts")
        delta = None
        if gas_ev is not None and item["status"] == "intact":
            excess = item["energy_ev"] - clean_ev - n*gas_ev
            delta = excess/n
            lines.append(dict(name=item["name"], amount=n, excess_ev=excess, area_a2=area_a2))
        rows.append(dict(**item, coverage=n/site_count, adsorption_ev=delta))
    diagram = None
    if gas_ev is not None and mu_range_ev is not None:
        diagram = surface_envelope(lines, mu_range_ev, equivalent_faces=False)
    return dict(states=rows, excess_diagram=diagram)


def contact_angle(radius_a, height_a, *, surface_z_a, exclude_a):
    """Fit a spherical cap to an axisymmetric density contour away from the wall."""
    r, z = np.asarray(radius_a, float), np.asarray(height_a, float)
    if (r.ndim != 1 or r.shape != z.shape or not np.isfinite([r, z]).all()
            or np.any(r < 0) or not 0 <= exclude_a < np.inf or not np.isfinite(surface_z_a)):
        raise ValueError("Check finite radii and heights and excluded layer thickness")
    keep = z >= surface_z_a + exclude_a
    r, z = r[keep], z[keep] - surface_z_a
    if len(z) < 4 or np.ptp(z) <= 1.e-8:
        raise ValueError("Insufficient independent cap heights")
    center, constant = np.linalg.lstsq(np.column_stack((2*z, np.ones(len(z)))),
                                       r*r+z*z, rcond=None)[0]
    fit = least_squares(lambda x: np.hypot(z-x[0], r)-x[1],
                        [center, np.sqrt(max(constant+center**2, 0.))])
    c, radius = fit.x
    if not fit.success or abs(c) >= radius:
        raise ValueError("Fitted cap does not intersect the surface")
    return dict(angle_deg=float(np.degrees(np.arccos(-c/radius))),
                footprint_a=float(np.sqrt(radius**2-c**2)),
                fit_rmse_a=float(np.sqrt(np.mean(fit.fun**2))), retained=len(z))


def wetting_series(time_ps, radius_a, height_a, density, *, level, surface_z_a,
                   exclude_a, equilibrium_start_ps=None, slab=None, pore=None):
    """Reconstruct the falling isodensity edge in a radial droplet movie.

    Density shape is (time, height, radius). Equilibrium is a user-selected
    window, not inferred from a single frame. An independent planar slab
    supplies compression-positive pressure diagonals (frames, 3) in GPa.
    The ideal cylindrical Lucas-Washburn law neglects inertia and gravity.
    """
    t, r, z, rho = (np.asarray(a, float) for a in
                    (time_ps, radius_a, height_a, density))
    if (any(v.ndim != 1 or not len(v) or not np.isfinite(v).all()
            or np.any(np.diff(v) <= 0) for v in (t, r, z))
            or rho.shape != (len(t), len(z), len(r)) or r[0] < 0
            or not np.isfinite(rho).all() or np.any(rho < 0)
            or not 0 < level < np.inf):
        raise ValueError("Check radial movie axes, shape, density and positive contour")
    frames = []
    for stamp, frame in zip(t, rho):
        radii, heights = [], []
        for h, line in zip(z, frame):
            if h < surface_z_a + exclude_a or np.max(line) < level:
                continue
            inside = line >= level
            if not inside[0] or inside[-1] or np.any(~inside[:-1] & inside[1:]):
                raise ValueError("Require one resolved central droplet per retained height")
            i = int(inside.sum())
            f = (line[i-1] - level) / (line[i-1] - line[i])
            radii.append(r[i-1] + f * (r[i] - r[i-1]))
            heights.append(h)
        fit = contact_angle(radii, heights, surface_z_a=surface_z_a,
                            exclude_a=exclude_a)
        frames.append(dict(time_ps=float(stamp), **fit))
    result = dict(frames=frames)
    if equilibrium_start_ps is not None:
        angles = [row["angle_deg"] for row in frames
                  if row["time_ps"] >= equilibrium_start_ps]
        if len(angles) < 2:
            raise ValueError("Supply at least two frames in the equilibrium window")
        result["equilibrium_angle_deg"] = float(np.mean(angles))
    if slab is not None:
        count, length = slab["interfaces"], slab["normal_length_a"]
        pressure = np.asarray(slab["pressure_diagonal_gpa"], float)
        if (type(count) is not int or count < 1 or not 0 < length < np.inf
                or pressure.ndim != 2 or pressure.shape[1] != 3
                or not len(pressure) or not np.isfinite(pressure).all()):
            raise ValueError("An independent slab with resolved interfaces is required")
        # gamma = Lz <Pzz - (Pxx + Pyy)/2> / N. One GPa A = 0.1 N/m.
        gamma = .1 * length * (pressure[:, 2].mean() - pressure[:, :2].mean()) / count
        result.update(interfaces=count, tension_n_m=float(gamma))
    if pore is not None:
        radius, eta = pore["radius_a"], pore["viscosity_pa_s"]
        if (slab is None or equilibrium_start_ps is None or gamma <= 0
                or not 0 < radius < np.inf or not 0 < eta < np.inf):
            raise ValueError("Require positive gamma, radius, viscosity and a static angle")
        angle = result["equilibrium_angle_deg"]
        # x^2 = R gamma cos(theta) t/(2 eta), converted from SI to A^2.
        result["spontaneous"] = angle < 90.
        if angle < 90.:
            slope = .01 * radius * gamma * np.cos(np.radians(angle)) / (2 * eta)
            result["penetration_a"] = np.sqrt(slope * (t - t[0])).tolist()
    return result
