"""Fixed-window trajectory analyses. All atom and bin indices start at zero."""

from collections import Counter

import numpy as np

from canvas.constants import AMU_TO_KG, KB_SI
from canvas.core.response_fit import finite_array

from ._geometry import validate_trajectory
from .events import cascade_damage
from .thermal_protocols import compare_heat_runs, spatial_heat_balance


def interface_windows(time_fs, heat_ev, depth_a, temperature_k, interface_a,
                      windows_a, area_a2, paths, tolerance):
    """Compare preselected hot/cold fit bins. Never optimize a fit window.

    Each row contains four absolute depths [hot_lo, hot_hi, cold_lo, cold_hi].
    G=J/ΔT is undefined for an unresolved jump, including zero resistance.
    """
    z, temp = finite_array(depth_a, 1), finite_array(temperature_k, 2)
    if temp.shape != (len(time_fs), len(z)):
        raise ValueError("Expected one temperature per time and depth")
    rows, g = [], []
    for a, b, c, d in finite_array(windows_a, 2):
        if not a < b < interface_a < c < d:
            raise ValueError("Use disjoint bulk windows straddling the interface")
        ids = ((a <= z) & (z <= b)) | ((c <= z) & (z <= d))
        row = spatial_heat_balance(time_fs, heat_ev, z[ids], temp[:, ids],
                                   interface_a, paths, tolerance, area_a2=area_a2)
        r = row["resistance_m2_k_w"]
        row.update(bins=np.flatnonzero(ids), conductance_w_m2_k=1/r if r else None)
        if r:
            g.append(1/r)
        rows.append(row)
    spread = np.ptp(g)/np.mean(g) if len(g) == len(rows) and len(g) > 1 else None
    return dict(fits=rows, relative_span=spread,
                consistent=spread is not None and spread <= tolerance)


def heat_size_scan(length_a, forward, reverse, material):
    """Extrapolate one selected bulk side of matched two-material NEMD runs."""
    if material not in (0, 1):
        raise ValueError("Select bulk material 0 or 1 in a common material order")

    def side(rows):
        results = []
        for row in rows:
            k = finite_array(row["conductivity_w_m_k"], 1)
            if (k.shape != (2,) or min(k) <= 0 or
                    not 0 < row["heat_flux_w_m2"] < np.inf):
                raise ValueError("Require two positive conductivities and flux magnitude")
            results.append(dict(row, conductivity_w_m_k=k[material]))
        return results
    return compare_heat_runs(length_a, side(forward), side(reverse))


def shear_response(depth_a, flow_m_s, stress_xy_gpa):
    """Fit dv_x/dy in s^-1. Use tensile-positive Cauchy stress, not pressure."""
    x = finite_array(depth_a, 1)
    v = finite_array(flow_m_s, 2)
    tau = finite_array(stress_xy_gpa, 1)
    if (v.shape != (len(tau), len(x)) or len(x) < 3
            or np.any(np.diff(x) <= 0) or not np.all(np.ptp(v, axis=1))):
        raise ValueError("Use distinct bulk depths and a nonuniform flow per run")
    slope, intercept = np.polyfit(x-x.mean(), v.T, 1)
    rates = slope*1e10
    if np.any(tau*rates <= 0):
        raise ValueError("Zero or nondissipative stress-rate pair; check stress sign")
    eta = tau*1e9/rates
    # Each run has its own streaming offset, shared by all depth bins.
    residual = v-intercept[:, None]-slope[:, None]*(x-x.mean())
    exponent = None
    if len(np.unique(np.abs(rates).round(5))) >= 3:
        exponent = np.polyfit(np.log(abs(rates)), np.log(abs(tau)*1e9), 1)[0]
    return dict(rate_s=rates, viscosity_pa_s=eta, power_exponent=exponent,
                rms_m_s=np.sqrt(np.mean(residual**2, axis=1)))


def _chains(old, new, ids):
    """Connected components of directed jumps sharing a source or destination."""
    owner = {}
    parent = {i: i for i in ids}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in ids:
        for site in (old[i], new[i]):
            first = owner.setdefault(site, i)
            parent[root(i)] = root(first)
    components = {}
    for i in ids:
        components.setdefault(root(i), []).append(i)
    return [dict(atoms=part, closed=Counter(old[part]) == Counter(new[part]))
            for part in components.values() if len(part) > 1]


def cooperative_hops(sites, unwrapped_a, lags):
    """Resolve frame-coincident directed hops and collective displacement.

    Mself = <sum_i |dr_i|²>/N, Mcoll = <|sum_i dr_i|²>/N in Å².
    Cross terms include both orders. No diffusive-limit assumption is made.
    """
    q = np.asarray(sites)
    xyz = finite_array(unwrapped_a, 3)
    if (q.shape != xyz.shape[:2] or q.dtype.kind not in "iu" or q.min() < 0
            or xyz.shape[2] != 3 or not len(lags)):
        raise ValueError("Require unwrapped (time, particle, 3) and assigned integer sites")
    graph, events = Counter(), []
    for i, (old, new) in enumerate(zip(q, q[1:]), 1):
        ids = np.flatnonzero(old != new)
        pairs = list(zip(old[ids], new[ids]))
        graph.update(pairs)
        if len(ids) > 1:
            events.append(dict(frame=i, atoms=ids, chains=_chains(old, new, ids),
                               closed=Counter(old[ids]) == Counter(new[ids])))
    rows = []
    for lag in lags:
        if type(lag) is not int or not 0 < lag < len(q):
            raise ValueError("Lags must be positive frame offsets inside the trajectory")
        dr = xyz[lag:]-xyz[:-lag]
        own = np.sum(dr*dr)/(len(dr)*q.shape[1])
        total = np.sum(dr.sum(axis=1)**2)/(len(dr)*q.shape[1])
        rows.append(dict(lag=lag, origins=len(dr), self_a2=own,
                         collective_a2=total, cross_a2=total-own))
    return dict(edges=[[a, b, count] for (a, b), count in sorted(graph.items())],
                simultaneous=events, moments=rows)


def hysteresis(temperature_k, order, turning_index, threshold):
    """Interpolate unique order crossings. These are protocol temperatures."""
    t, q = finite_array(temperature_k, 1), finite_array(order, 1)
    k = turning_index
    if (type(k) is not int or q.shape != t.shape or not 0 < k < len(t)-1
            or t.min() < 0 or np.any(np.diff(t[:k+1]) <= 0)
            or np.any(np.diff(t[k:]) >= 0) or not np.isfinite(threshold)):
        raise ValueError("Require a strictly increasing then decreasing schedule")

    def crossing(temp, y):
        # Count an exact hit once. Reject plateaus, tangencies and recrossings.
        mask = y != threshold
        ids = np.flatnonzero(mask)
        j = np.flatnonzero(np.diff((y[mask] > threshold).astype(int)))
        if len(j) != 1 or (~mask).sum() > 1:
            return None
        i = ids[j[0]]
        if not mask.all() and mask[i+1]:
            return None
        return temp[i]+(temp[i+1]-temp[i])*(threshold-y[i])/(y[i+1]-y[i])

    up, down = crossing(t[:k+1], q[:k+1]), crossing(t[k:], q[k:])
    resolved = up is not None and down is not None
    return dict(heating_k=up, cooling_k=down, width_k=up-down if resolved else None,
                midpoint_k=(up+down)/2 if resolved else None, resolved=resolved)


def defect_evolution(positions_a, cell_a, pbc, reference_sites_a, time_fs, *,
                     lines_a=None, boundary_a=None, period_a=None):
    """Track point defects, supplied unwrapped core polylines and one GB.

    Require boundary motion below half a period between adjacent observations.
    Core extraction and boundary segmentation are separate inputs.
    """
    h = finite_array(cell_a, 2)
    xyz, _ = validate_trajectory(positions_a, h)
    t = finite_array(time_fs, 1)
    flags = np.asarray(pbc)
    if (len(t) != len(xyz) or len(t) < 2 or np.any(np.diff(t) <= 0)
            or flags.shape != (3,) or flags.dtype.kind != "b"):
        raise ValueError("Use three PBC flags and strictly ordered frame times")
    report = cascade_damage(xyz, h, pbc, reference_sites_a, 1.)
    report.update(time_fs=t, observation_fs=t[-1]-t[0])
    if lines_a is not None:
        if len(lines_a) != len(t):
            raise ValueError("Supply a list of dislocation curves per frame")
        lengths = []
        for frame in lines_a:
            length = 0.
            for curve in frame:
                path = finite_array(curve, 2)
                if path.shape[1] != 3 or len(path) < 2:
                    raise ValueError("Require Cartesian polylines")
                length += np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            lengths.append(length)
        report["line_length_a"] = lengths
        report["density_m2"] = np.array(lengths)*1e20/abs(np.linalg.det(h))
    if boundary_a is not None:
        z = finite_array(boundary_a, 1)
        if z.shape != t.shape or period_a is None or not 0 < period_a < np.inf:
            raise ValueError("Declare the repeat distance and boundary per frame")
        dz = np.diff(z)/period_a
        if np.any(np.isclose(abs(dz-np.rint(dz)), .5)):
            raise ValueError("Ambiguous half-period boundary displacement")
        shift = np.unwrap(z, period=period_a)-z[0]
        report.update(boundary_shift_a=shift, speed_m_s=1e5*np.diff(shift)/np.diff(t))
    return report


def spatial_fields(labels, volumes_a3, masses_amu, velocities_m_s, virial_ev,
                   heat_ev_a_fs, displacement_a, duration_fs, order):
    """Co-register atomic fields on supplied spatial bins at the time origin.

    virial_ev is the signed tensile stress-volume contribution per atom
    (3x3). The streaming velocity is subtracted before kinetic stress and
    T=Σm|v-u|²/(3(N-1)kB). Heat current must already exclude convection.
    D=MSD/(6t) is a finite-lag estimator, not an asymptotic diffusion fit.
    """
    ids, mass = np.asarray(labels), finite_array(masses_amu, 1)
    volumes = finite_array(volumes_a3, 1)
    v, current, dr = [finite_array(a, 2) for a in
                      (velocities_m_s, heat_ev_a_fs, displacement_a)]
    w, q = finite_array(virial_ev, 3), finite_array(order, 1)
    n = len(mass)
    if (ids.shape != (n,) or ids.dtype.kind not in "iu" or ids.min() < 0
            or max(ids) >= len(volumes) or min(volumes) <= 0 or min(mass) <= 0
            or w.shape != (n, 3, 3) or q.shape != ids.shape
            or any(a.shape != (n, 3) for a in (v, current, dr))
            or not 0 < duration_fs < np.inf):
        raise ValueError("Check atom axis, bin volumes, masses and elapsed time")
    from canvas.constants import EV_TO_JOULE

    rows = []
    for i, volume in enumerate(volumes):
        use = ids == i
        count = int(use.sum())
        if not count:
            rows.append(dict(count=0))
            continue
        flow = np.average(v[use], axis=0, weights=mass[use])
        dv = v[use]-flow
        kinetic = dv.T @ (mass[use, None]*AMU_TO_KG*dv)
        rows.append(dict(
            count=count, flow_m_s=flow, order=q[use].mean(),
            temperature_k=np.trace(kinetic)/(3*(count-1)*KB_SI) if count > 1 else None,
            stress_gpa=(w[use].sum(axis=0)*EV_TO_JOULE-kinetic)*1e21/volume,
            heat_w_m2=current[use].sum(axis=0)*EV_TO_JOULE*1e35/volume,
            finite_lag_m2_s=np.sum(dr[use]**2)*1e-5/(6*count*duration_fs),
        ))
    return dict(bins=rows)


def surface_diffusion(unwrapped_a, cell_a, height_range_a, timestep_fs, *,
                      fit_range=None, block_frames=None):
    """Condition lateral MSD on continuous residence during the chosen window.

    Input (time, atom, Cartesian component) must be in the substrate frame.
    Select by signed height above the origin along a×b. Project onto an
    orthonormal in-plane basis before fitting <|dr_parallel|²> = 4Dt + b.
    Atoms that arrive or leave during the window do not enter the fit.
    """
    from .diffusion import diagnose_diffusion
    from .transport import compute_msd

    cell = finite_array(cell_a, 2)
    xyz, _ = validate_trajectory(unwrapped_a, cell)
    lo, hi = finite_array(height_range_a, 1)
    if len(xyz) < 2 or not 0 < timestep_fs < np.inf or not lo < hi:
        raise ValueError("Require two or more frames and an ordered height interval")
    normal = np.cross(*cell[:2])
    normal /= np.linalg.norm(normal)
    t = cell[0]/np.linalg.norm(cell[0])
    height = xyz @ normal
    keep = np.flatnonzero(((height >= lo) & (height <= hi)).all(axis=0))
    if not len(keep):
        return dict(status="no_residents", residents=[], diffusion_m2_s=None)
    basis = np.array([t, np.cross(normal, t), normal])
    coords = xyz[:, keep] @ basis.T
    time, _, parts = compute_msd(coords, np.arange(len(keep)), timestep_fs/1000,
                                 return_components=True)
    diagnostic = diagnose_diffusion(time, parts[:, :2].sum(axis=1), coords,
                                    [0, 1], fit_range, block_frames)
    d = diagnostic["D_cm2_s"]
    return dict(status=diagnostic["status"], residents=keep, basis=basis,
                diffusion_m2_s=None if d is None else d*1e-4, diagnostic=diagnostic)
