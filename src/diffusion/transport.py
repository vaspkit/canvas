"""Continuous-time displacement statistics for a piecewise constant KMC walk."""

import numpy as np
from scipy.stats import chi2, t as student

from canvas.constants import KB_EV_PER_KELVIN


def time_average(events, count, lag):
    """Return tracer and summed displacement tensors in Å² at lag seconds.

    Breakpoints of r(t+lag)-r(t) are the union of event times and their
    lag-shifted copies. Integrate exactly over the valid origin interval.
    """
    rows = np.asarray(events, float)
    times = rows[:, 0]
    if not 0 < lag < times[-1] or np.any(np.diff(times) <= 0) or times[0] <= 0:
        raise ValueError("Use increasing event times and 0 < lag < duration")
    cuts = np.unique(np.clip(np.r_[0., times, times-lag], 0., times[-1]-lag))
    origins = (cuts[1:]+cuts[:-1])/2
    weights = np.diff(cuts)/cuts[-1]
    summed = np.zeros((len(weights), 3))
    tracer = np.zeros((3, 3))
    for k in range(count):
        subset = rows[rows[:, 1] == k+1]
        xyz = np.vstack((np.zeros(3), subset[:, 3:].cumsum(axis=0)))
        index = np.searchsorted(subset[:, 0], [origins, origins+lag], side="right")
        dr = xyz[index[1]]-xyz[index[0]]
        summed += dr
        tracer += dr.T @ (weights[:, None]*dr)
    return tracer/count, summed.T @ (weights[:, None]*summed)


def arrhenius(temperature, values, errors=None, power=0):
    """Fit ln(y T^power) against 1/kBT, with independent standard errors."""
    temp, y = map(lambda v: np.asarray(v, float), (temperature, values))
    if (temp.ndim != 1 or y.shape != temp.shape or len(np.unique(temp)) < 3
            or not np.isfinite([temp, y]).all() or min(temp) <= 0 or min(y) <= 0):
        raise ValueError("Need positive observations at three or more temperatures")
    design = np.column_stack((np.ones(len(y)), -1/(KB_EV_PER_KELVIN*temp)))
    if not np.isfinite(power):
        raise ValueError("Use a finite temperature exponent")
    target = np.log(y)+power*np.log(temp)
    # Compare nested linear and quadratic models in inverse temperature.
    # Known independent log errors give Δχ² with one additional parameter.
    # Without error bars no absolute goodness-of-fit claim is made.
    curvature = (design[:, 1] - design[:, 1].mean())**2
    if errors is not None:
        sigma = np.asarray(errors, float)
        if sigma.shape != y.shape or np.any(sigma <= 0) or not np.isfinite(sigma).all():
            raise ValueError("Invalid independent errors")
        design *= (y/sigma)[:, None]
        target *= y/sigma
        curvature *= y/sigma
    beta = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = target-design @ beta
    dof = len(y)-2
    cov = np.linalg.inv(design.T @ design)
    if errors is None:
        cov *= residual @ residual/dof
    half = np.sqrt(cov[1, 1])*(student.ppf(.975, dof) if errors is None else 1.96)
    p_value = None
    if errors is not None:
        extended = np.column_stack((design, curvature))
        coeff, _, rank, _ = np.linalg.lstsq(extended, target, rcond=None)
        if rank == 3:
            remainder = target - extended @ coeff
            gain = residual @ residual - remainder @ remainder
            p_value = float(chi2.sf(gain, 1))
    return dict(curvature_p=p_value,
                non_arrhenius_warning=None if p_value is None else p_value < .05,
                activation_eV=float(beta[1]), prefactor=float(np.exp(beta[0])),
                interval_eV=[float(beta[1]-half), float(beta[1]+half)],
                scaled_residual=residual.tolist())


def transport(events, count, lags, temperature, volume=None, charge=None):
    """Fit one-species tracer and collective diffusion tensors in m²/s.

    Each lag uses exact time averages of a jump trajectory. Fit an intercept
    and divide each covariance slope by two, and the collective sum by N.
    Conductivities require a physical 3D volume in Å³ and charge in e.
    The reported fit alone does not establish a diffusive regime.
    """
    from canvas.constants import ELEMENTARY_CHARGE_SI, KB_SI

    t = np.asarray(lags, float)
    if (t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or count < 1):
        raise ValueError("Supply three or more increasing lags and mobile particles")
    moments = np.asarray([time_average(events, count, lag) for lag in t])
    moments[:, 1] /= count
    dt = t-t.mean()
    tensors = np.einsum("i,ijkl->jkl", dt, moments)/(2*(dt @ dt))*1e-20
    apparent = np.trace(tensors, axis1=1, axis2=2)/3
    tracer, collective = apparent
    frequency = len(events)/events[-1][0]/count
    jump = np.asarray(events)[:, 3:]
    uncorrelated = frequency*np.mean(np.sum(jump**2, axis=1))*1e-20/6.
    result = dict(lags_s=t.tolist(), tracer_A2=moments[:, 0].tolist(),
                  collective_A2=moments[:, 1].tolist(),
                  tracer_m2_s=tensors[0].tolist(), collective_m2_s=tensors[1].tolist(),
                  jumps_per_particle_s=frequency,
                  correlation_factor=float(tracer/uncorrelated) if uncorrelated else None,
                  regime="window_fit_only")
    if charge is not None:
        if (not volume or volume <= 0 or temperature <= 0 or not charge
                or not np.isfinite([temperature, volume, charge]).all()):
            raise ValueError("Require 3D volume, positive K and nonzero charge")
        # sigma_NE = N q² D_tr / (V kT), sigma_E = N q² D_coll / (V kT).
        scale = count*(charge*ELEMENTARY_CHARGE_SI)**2/(volume*1e-30*KB_SI*temperature)
        result.update(nernst_einstein_S_m=(scale*tensors[0]).tolist(),
                      einstein_S_m=(scale*tensors[1]).tolist(),
                      haven=float(tracer/collective)
                      if tracer > 0 and collective > 0 else None)
    return result


def host_transport(host, events, params):
    """Apply the dimensional convention to one complete or prefix walk.

    For two periodic lattice rows a,b the areal number density is N/|a×b|.
    Project the 3x3 Cartesian diffusion tensors into their physical plane
    before computing G = N q² P D P / (A kT) in S. Keep raw 3D moments.
    Only an explicit physical layer thickness h permits sigma = G/h (S/m).
    """
    from canvas.constants import ELEMENTARY_CHARGE_SI, KB_SI

    n = len(params["occupied"])
    charge, temp = params["charge_e"], params["temperature_k"]
    args = (events, n, params["lags_s"], temp)
    if not charge or all(host.pbc):
        return transport(*args, host.volume, charge or None)
    a, b = host.lattice[np.asarray(host.pbc, bool)]
    normal = np.cross(a, b)
    area = np.linalg.norm(normal)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Degenerate periodic plane")
    normal /= area
    plane = np.eye(3)-np.outer(normal, normal)
    data = transport(*args)
    scale = n*(charge*ELEMENTARY_CHARGE_SI)**2/(area*1e-20*KB_SI*temp)
    thickness = params["effective_thickness_angstrom"]
    traces = []
    for name, field in (("nernst_einstein", "tracer"), ("einstein", "collective")):
        sheet = scale*(plane @ data[field+"_m2_s"] @ plane)
        traces.append(float(np.trace(sheet)))
        data[name+"_sheet_S"] = sheet.tolist()
        if thickness:
            data[name+"_S_m"] = (sheet/(thickness*1e-10)).tolist()
    data.update(area_A2=float(area), effective_thickness_A=thickness or None,
                haven=traces[0]/traces[1] if min(traces) > 0 else None)
    return data



def decompose_channels(events, count, lags_s, channels, *, duration_s=None):
    """Split tracer and collective tensor fits at fixed lags into ordered pairs.

    Each event is assigned one channel label. Integrate on the union of all
    breakpoints, so short returns and inter-ion correlations retain signs.
    The sum over BOTH channel indices reconstructs the corresponding tensor.
    Explicit duration includes a final right-censored residence interval.
    """
    rows = np.asarray(events, float)
    labels, channel_id = np.unique(channels, return_inverse=True)
    lags = np.asarray(lags_s, float)
    if (type(count) is not int or count < 1 or rows.ndim != 2 or rows.shape[1] != 6
            or not len(rows) or np.shape(channels) != (len(rows),)
            or not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) < 0)
            or rows[0, 0] <= 0 or not np.isin(rows[:, 1], np.arange(1, count+1)).all()
            or lags.ndim != 1 or len(lags) < 3 or not np.isfinite(lags).all()
            or min(lags) <= 0 or np.any(np.diff(lags) <= 0)):
        raise ValueError("Expected ordered KMC events, one label per event and valid lags.")
    duration = rows[-1, 0] if duration_s is None else float(duration_s)
    if not np.isfinite(duration) or duration < rows[-1, 0] or max(lags) >= duration:
        raise ValueError("Observe all jumps and allow positive origin support per lag.")
    centered = lags - lags.mean()
    tensors = np.zeros((2, len(labels), len(labels), 3, 3))
    times = rows[:, 0]
    for lag, weight in zip(lags, centered):
        cuts = np.unique(np.clip(np.r_[0., times, times-lag, duration-lag],
                                 0., duration-lag))
        origins = (cuts[1:]+cuts[:-1])/2
        weights = np.diff(cuts)/cuts[-1]
        summed = np.zeros((len(origins), len(labels), 3))
        for particle in range(1, count+1):
            mask = rows[:, 1] == particle
            jumps = np.zeros((mask.sum()+1, len(labels), 3))
            jumps[np.arange(1, len(jumps)), channel_id[mask]] = rows[mask, 3:]
            path = jumps.cumsum(axis=0)
            pair = np.searchsorted(times[mask], [origins, origins+lag], side="right")
            dx = path[pair[1]] - path[pair[0]]
            summed += dx
            tensors[0] += weight*np.einsum("i,iac,ibd->abcd", weights, dx, dx)
        tensors[1] += weight*np.einsum("i,iac,ibd->abcd", weights, summed, summed)
    tensors *= .5e-20/(count*(centered @ centered))
    return dict(channels=labels.tolist(), tracer_m2_s=tensors[0],
                collective_m2_s=tensors[1], distinct_m2_s=tensors[1]-tensors[0],
                lags_s=lags, regime="window_fit_only")


def directional_transport(sample, directions, region, volume_a3, *, count, temperature_k,
                          charge_e, mass_amu, pressure_gpa, strain, prefactor_source,
                          event_source):
    """Project one independently fitted 3D region, with its own carrier density.

    The supplied rates already correspond to this pressure, strain and isotope.
    Mass is provenance, never an extra multiplier on the diffusion coefficient.
    """
    from canvas.constants import ELEMENTARY_CHARGE_SI, KB_SI

    u = np.asarray(directions, float)
    eps = np.asarray(strain, float)
    vals = [temperature_k, mass_amu, volume_a3, count]
    if (u.ndim != 2 or u.shape[1] != 3 or len(u) < 2 or not np.isfinite(u).all()
            or np.any(np.linalg.norm(u, axis=1) == 0) or eps.shape != (3, 3)
            or not np.isfinite(eps).all() or not np.allclose(eps, eps.T)
            or not np.isfinite(vals+[charge_e, pressure_gpa]).all() or min(vals) <= 0
            or int(count) != count or charge_e == 0 or not all((region, event_source, prefactor_source))):
        raise ValueError("Supply directions, strain tensor, region, carrier count and physical inputs.")
    u = u/np.linalg.norm(u, axis=1)[:, None]
    scale = count*(charge_e*ELEMENTARY_CHARGE_SI)**2/(volume_a3*1e-30*KB_SI*temperature_k)
    out = dict(region=region, directions=u, count=count, volume_a3=volume_a3,
               temperature_k=temperature_k, pressure_gpa=pressure_gpa, strain=eps,
               charge_e=charge_e, mass_amu=mass_amu, prefactor_source=prefactor_source,
               event_source=event_source)
    for kind, observable in (("tracer", "nernst_einstein"), ("collective", "einstein")):
        tensor = np.asarray(sample[kind+"_m2_s"], float)
        if (tensor.shape != (3, 3) or not np.isfinite(tensor).all()
                or not np.allclose(tensor, tensor.T, atol=0.)):
            raise ValueError("Require symmetric Cartesian transport tensors.")
        d = np.einsum("ij,ij->i", u @ tensor, u)
        out[kind+"_m2_s"] = d
        out[observable+"_s_m"] = scale*d
        out[kind+"_anisotropy"] = max(d)/min(d) if min(d) > 0 else None
    out["haven"] = [a/b if min(a, b) > 0 else None
                    for a, b in zip(out["tracer_m2_s"], out["collective_m2_s"])]
    return out


def kmc_channels(events, occupied, edges, lags_s, *, labels=None):
    """Recover the reversible saddle for each KMC jump and fit cross moments.

    Input is the event table, initial one-based occupations and edges of
    a single diffusion result. The endpoint pair alone cannot distinguish
    different images. Match the full signed Cartesian increment in Å too.
    """
    if labels is None:
        labels = [edge["saddle_id"] for edge in edges]
    if not edges or len(labels) != len(edges) or np.asarray(labels).ndim != 1:
        raise ValueError("Require one channel label per reversible hop.")
    by_pair = {}
    for edge, label in zip(edges, labels):
        i, j = edge["initial_site"], edge["final_site"]
        dx = np.asarray(edge["displacement_A"], float)
        if dx.shape != (3,) or not np.isfinite(dx).all():
            raise ValueError("Each edge needs a finite Cartesian jump vector.")
        by_pair.setdefault((i, j), []).append((dx, label))
        by_pair.setdefault((j, i), []).append((-dx, label))
    sites = list(occupied)
    if len(set(sites)) != len(sites):
        raise ValueError("Initial occupied sites must be distinct.")
    sequence = []
    for time, particle, target, *dx in events:
        if (not 1 <= particle <= len(sites) or int(particle) != particle
                or len(dx) != 3):
            raise ValueError("Invalid one-based particle or jump vector.")
        k = int(particle)-1
        candidates = by_pair.get((sites[k], target), [])
        matches = [label for vector, label in candidates
                   if np.allclose(vector, dx, atol=1e-10, rtol=0)]
        if len(matches) != 1 or (target != sites[k] and target in sites):
            raise ValueError("Jump violates exclusion or lacks a unique signed edge.")
        sequence.append(matches[0])
        sites[k] = target
    return dict(event_channels=sequence,
                **decompose_channels(events, len(sites), lags_s, sequence))
