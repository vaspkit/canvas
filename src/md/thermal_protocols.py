"""Fixed-cell Langevin protocols, nonequilibrium heat and quench diagnostics."""

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, EV_TO_JOULE
from .base import copy_md_structure
from .nve import VelocityVerlet
from .nvt import LangevinNVT


def dual_bath(structure, potential, hot, cold, temperature_k, steps,
              timestep_fs, friction_per_fs, seed, *, layers=()):
    """NVE propagation and exact OU kicks in disjoint atom-labelled baths.

    Temperature pair is hot then cold. The cumulative signed heat in eV
    includes only the kinetic energy change at each bath kick.
    """
    from ._geometry import selection

    baths = [selection(ids, structure.num_atoms) for ids in (hot, cold)]
    if (np.intersect1d(*baths).size or not np.all(structure.selective_mask)
            or type(steps) is not int or steps < 1 or len(temperature_k) != 2
            or not np.isfinite([*temperature_k, friction_per_fs]).all()
            or not temperature_k[0] > temperature_k[1] > 0 or friction_per_fs <= 0):
        raise ValueError("Use disjoint unconstrained baths, positive friction and hot > cold > 0.")
    state = copy_md_structure(structure, structure.pbc)
    md = VelocityVerlet(state, potential, timestep_fs, fix_com=False)
    md.run(0)
    rng = np.random.default_rng(seed)
    decay = np.exp(-friction_per_fs*timestep_fs)
    heat = np.zeros((steps+1, 2))
    def temperatures():
        return [
            float(np.sum(md.masses[g] * md.velocities[g]**2)
                  / (3 * len(g) * BOLTZMANN_CONSTANT_EV_K))
            for g in layers
        ]

    profile = [temperatures()] if layers else None
    energy = [md.get_conserved_quantity()]
    for i in range(1, steps+1):
        md.run(1)
        for k, group in enumerate(baths):
            old = md.velocities[group]
            mass = md.masses[group]
            width = np.sqrt((1-decay**2)*BOLTZMANN_CONSTANT_EV_K*temperature_k[k]/mass)
            new = decay*old + width*rng.normal(size=old.shape)
            heat[i, k] = .5*np.sum(mass*(new**2-old**2))
            md.velocities[group] = new
        if layers:
            profile.append(temperatures())
        energy.append(md.get_conserved_quantity())
    state.velocities = md.velocities.copy()
    cumulative = heat.cumsum(axis=0)
    result = dict(time_fs=np.arange(steps+1)*timestep_fs, heat_ev=cumulative,
                energy_ev=np.asarray(energy), final_structure=state,
                balance_error_ev=np.asarray(energy)-energy[0]-cumulative.sum(axis=1))
    if layers:
        result["layer_temperatures_k"] = np.asarray(profile)
    return result


def heat_balance(time_fs, heat_ev, area_a2, paths, gradient_k_a, temperature_drop_k,
                 tolerance):
    """Diagnose a chosen steady interval and infer kappa and boundary resistance.

    Provide the measured gradient magnitude and temperature discontinuity
    in the hot-to-cold direction. Two equivalent periodic paths share heat.
    """
    t, q = np.asarray(time_fs, float), np.asarray(heat_ev, float)
    if (t.ndim != 1 or len(t) < 8 or q.shape != (len(t), 2)
            or not np.isfinite(t).all() or not np.isfinite(q).all()
            or np.any(np.diff(t) <= 0) or paths not in (1, 2)
            or not np.isfinite([area_a2, gradient_k_a, temperature_drop_k, tolerance]).all()
            or not 0 < tolerance < 1 or min(area_a2, gradient_k_a) <= 0
            or temperature_drop_k < 0):
        raise ValueError("Check time, two bath histories, paths, area and positive gradient.")
    slopes = np.polyfit(t, q, 1)[0]
    halves = np.array([np.polyfit(t[ids], q[ids], 1)[0]
                       for ids in np.array_split(np.arange(len(t)), 2)])
    net = (slopes[0]-slopes[1])/2
    steady = (slopes[0] > 0 > slopes[1] and abs(slopes.sum()) <= tolerance*net
              and np.max(abs(halves-slopes)) <= tolerance*net)
    flux = net*EV_TO_JOULE*1e35/(paths*area_a2) if steady else None
    return dict(status="candidate" if steady else "unresolved", heat_flux_w_m2=flux,
                slopes_ev_fs=slopes, half_slopes_ev_fs=halves, area_a2=area_a2, paths=paths,
                conductivity_w_m_k=flux/(gradient_k_a*1e10) if steady else None,
                resistance_m2_k_w=temperature_drop_k/flux if steady else None)


def quench(structure, potential, steps_by_stage, high_k, low_k, timestep_fs,
           friction_per_fs, seed, sample_interval, cutoff_a):
    """Run fixed-volume melt, hold, linear cooling and low-T anneal.

    Temperatures in K are targets. Structural measurements use a supplied
    first-shell cutoff. A protocol name does not establish the liquid phase.
    """
    from .ordering import compute_steinhardt

    if (len(steps_by_stage) != 4 or any(type(i) is not int or i < 1 for i in steps_by_stage)
            or type(sample_interval) is not int or sample_interval < 1
            or not np.isfinite([high_k, low_k, cutoff_a, friction_per_fs]).all()
            or not high_k > low_k > 0 or min(cutoff_a, friction_per_fs) <= 0
            or not all(structure.pbc)):
        raise ValueError("Specify a periodic bulk, four positive stage lengths and hot > cold > 0.")
    state = copy_md_structure(structure, structure.pbc)
    md = LangevinNVT(state, potential, timestep_fs, high_k, friction_per_fs, seed=seed)
    md.run(0)
    samples = []
    for stage, steps in zip(("melt", "hold", "cool", "anneal"), steps_by_stage):
        for k in range(1, steps+1):
            if stage == "cool":
                md.target_t = high_k + (low_k-high_k)*k/steps
                md._update_coefficients()
            md.run(1)
            if k % sample_interval and k < steps:
                continue
            order = compute_steinhardt(md.positions, md.cell, cutoff_a, (6,), w_values=())
            samples.append(dict(time_fs=md.time_fs, stage=stage, target_k=md.target_t,
                                temperature_k=md.get_temperature(), energy_ev=md.potential_energy,
                                coordination=order["coordination"], q6=order["local_q"][6],
                                positions_a=md.positions.copy()))
    return dict(samples=samples, seed=seed,
                cooling_rate_k_ps=(high_k-low_k)*1000/(steps_by_stage[2]*timestep_fs),
                density_g_cm3=sum(state.masses)*1.66053906660/state.volume)


def glass_intersection(temperature_k, observable, low_range, high_range, *, crystallized):
    """Intersect separate cooling branches. Require a crystallization assessment."""
    t, y = np.asarray(temperature_k, float), np.asarray(observable, float)
    if type(crystallized) is not bool:
        raise ValueError("Supply an explicit crystallization flag.")
    if crystallized:
        return dict(status="crystallized", crossover_k=None)
    if (t.ndim != 1 or y.shape != t.shape or not np.isfinite([t, y]).all()
            or np.any(t <= 0) or low_range[1] >= high_range[0]):
        raise ValueError("Require finite cooling data and nonoverlapping fit intervals.")
    fits = []
    for lo, hi in (low_range, high_range):
        mask = (t >= lo) & (t <= hi)
        if len(np.unique(t[mask])) < 3:
            raise ValueError("Use at least three temperatures per fit interval.")
        fits.append(np.polyfit(t[mask], y[mask], 1))
    slope, offset = np.subtract(*fits)
    cross = -offset/slope if slope else None
    valid = cross is not None and low_range[1] <= cross <= high_range[0]
    return dict(status="rate_dependent_crossover" if valid else "unresolved",
                crossover_k=cross if valid else None, fits=fits,
                ranges_k=[low_range, high_range])



def compare_heat_runs(length_a, forward, reverse):
    """Compare matched reversed biases and extrapolate 1/kappa versus 1/L."""
    length = np.asarray(length_a, float)
    if (length.ndim != 1 or len(length) != len(forward) or len(length) != len(reverse)
            or len(np.unique(length)) < 3 or not np.isfinite(length).all() or min(length) <= 0):
        raise ValueError("Use at least three distinct lengths with matched directions.")
    for a, b in zip(forward, reverse):
        if (a["status"] != "candidate" or b["status"] != "candidate"
                or a["paths"] != b["paths"] or a["area_a2"] != b["area_a2"]):
            raise ValueError("Need steady forward/reverse runs with the same geometry.")
    flux = np.array([[row["heat_flux_w_m2"] for row in rows]
                     for rows in (forward, reverse)])
    extrapolated = []
    for rows in (forward, reverse):
        values = np.array([row["conductivity_w_m_k"] for row in rows])
        slope, intercept = np.polyfit(1/length, 1/values, 1)
        extrapolated.append(dict(slope=slope, intercept=intercept,
                                 bulk_w_m_k=1/intercept if intercept > 0 else None))
    return dict(rectification=flux[0]/flux[1]-1, length_a=length,
                inverse_length_model=extrapolated)


def kinetic_friction(force_n, direction, *, normal_load_n, speed_m_s, area_a2,
                     bath, sink_power_w, tolerance):
    """Measure opposing force on the slider during a supplied steady interval."""
    force, u = np.asarray(force_n, float), np.asarray(direction, float)
    parameters = [normal_load_n, speed_m_s, area_a2, sink_power_w, tolerance]
    if (force.ndim != 2 or force.shape[1] != 3 or len(force) < 4 or not np.isfinite(force).all()
            or u.shape != (3,) or not np.isfinite(u).all() or not np.linalg.norm(u)
            or not np.isfinite(parameters).all() or min(parameters[:3]) <= 0
            or not 0 < tolerance < 1 or sink_power_w < 0 or not bath):
        raise ValueError("Supply force samples, direction, positive load, speed, area and heat sink.")
    u = u/np.linalg.norm(u)
    drag = -force @ u
    power = drag.mean()*speed_m_s
    drift = abs(np.diff([chunk.mean() for chunk in np.array_split(drag, 2)])[0])
    steady = (power > 0 and abs(power-sink_power_w) <= tolerance*power
              and drift <= tolerance*drag.mean())
    return dict(direction=u, area_a2=area_a2, bath=bath, normal_load_n=normal_load_n,
                speed_m_s=speed_m_s, opposing_force_n=drag.mean(), half_difference_n=drift,
                coefficient=drag.mean()/normal_load_n, dissipation_w=power,
                sink_power_w=sink_power_w, steady_balance=bool(steady))


def wall_mobility(runs, spacing_a, start_a, threshold, temperature_k, drive_unit,
                  tolerance, *, allen_cahn=None):
    """Fit matched positive/negative drive pairs for each independent replica.

    Supply one temperature, a common initial center and preselected time
    intervals. Wall motion must be resolved between neighboring snapshots.
    Optional calibration assumes a single dimensionless order parameter
    phi and an isolated, translating tanh wall. Supply the full jump,
    tanh width in metres and signed change in right-minus-left bulk free
    energy density in J/m³ per unit of drive.
    """
    from canvas.ferroelectricity.domains import wall_profile

    if (not np.isfinite([spacing_a, start_a, threshold, temperature_k, tolerance]).all()
            or min(spacing_a, threshold, temperature_k) <= 0 or not drive_unit
            or not 0 < tolerance < 1):
        raise ValueError("Supply positive spacing, threshold, temperature and drive units.")
    by_replica, results = {}, []
    for run in runs:
        t = np.asarray(run["time_fs"], float)
        profiles = np.asarray(run["profiles"], float)
        f = float(run["drive"])
        replica = by_replica.setdefault(run["replica"], {})
        if (t.ndim != 1 or len(t) < 6 or profiles.ndim != 2 or len(profiles) != len(t)
                or not np.isfinite(t).all() or not np.isfinite(profiles).all()
                or np.any(np.diff(t) <= 0) or f == 0 or not np.isfinite(f) or f in replica):
            raise ValueError("Require distinct signed drives and profiles with increasing physical times.")
        period = profiles.shape[1]*spacing_a
        centers, previous = [], start_a
        for row in profiles:
            walls = wall_profile(row, spacing_a, threshold)
            if len(walls) != 2:
                raise ValueError("Expect two resolved sign changes in each periodic profile.")
            shifts = (np.array([w["center_a"] for w in walls])-previous+period/2)%period-period/2
            if np.isclose(abs(shifts[0]), abs(shifts[1])):
                raise ValueError("Ambiguous wall correspondence.")
            previous += shifts[np.argmin(abs(shifts))]
            centers.append(previous)
        x = np.asarray(centers)
        velocity = np.polyfit(t, x, 1)[0]*1e5
        halves = [np.polyfit(t[i], x[i], 1)[0]*1e5 for i in np.array_split(np.arange(len(t)), 2)]
        pinned = np.ptp(x) < spacing_a
        steady = not pinned and abs(halves[0]-halves[1]) <= tolerance*abs(velocity)
        results.append(dict(replica=run["replica"], drive=f, velocity_m_s=velocity,
                            centers_a=x, pinned=bool(pinned), steady=bool(steady)))
        replica[f] = velocity
    if len(by_replica) < 2:
        raise ValueError("Supply independent repeats.")
    drives = sorted(next(iter(by_replica.values())))
    if drives != sorted(-x for x in drives) or any(sorted(r) != drives for r in by_replica.values()):
        raise ValueError("Match forward and reverse drives across replicas.")
    slopes = [np.polyfit(drives, [r[x] for x in drives], 1)[0] for r in by_replica.values()]
    resolved = all(r["steady"] for r in results)
    result = dict(runs=results, temperature_k=temperature_k, drive_unit=drive_unit,
                  slope_m_s_per_drive=np.mean(slopes) if resolved else None,
                  standard_error=np.std(slopes, ddof=1)/np.sqrt(len(slopes))
                  if resolved else None)
    if allen_cahn is None:
        return result
    jump = allen_cahn["order_parameter_jump"]
    width = allen_cahn["tanh_width_m"]
    bias = allen_cahn["delta_f_j_m3_per_drive"]
    if (not np.isfinite([jump, width, bias]).all() or jump == 0 or width <= 0
            or bias == 0):
        raise ValueError("Supply a nonzero phase jump, positive width and signed bias.")
    # For dphi/dt = -L delta F/delta phi, a rigid translating wall obeys
    # v * integral (phi')^2 dx = L*(f_right - f_left). With tanh(x/width)
    # this integral equals jump²/(3*width), in m^-1. L has units m³/(J s).
    response = np.array([[r[f] for f in drives] for r in by_replica.values()])
    fitted = np.outer(slopes, drives)
    resolved &= bool(np.all(np.abs(response-fitted) <= tolerance*np.abs(fitted)))
    factor = jump**2/(3*width*bias)
    coefficients = factor*np.asarray(slopes)
    resolved &= bool(np.all(coefficients > 0))
    result["allen_cahn"] = dict(
        **allen_cahn, model="scalar_tanh", status="candidate" if resolved else "unresolved",
        coefficient_m3_j_s=float(coefficients.mean()) if resolved else None,
        standard_error_m3_j_s=abs(factor)*result["standard_error"] if resolved else None,
    )
    return result


def mode_coupling(temperature_k, tau_ps, cooling_rate_k_ps, windows):
    """Fit log(tau/ps) = log A - gamma log((T-Tc)/K) per cooling rate."""
    from scipy.optimize import minimize_scalar

    t, tau = np.asarray(temperature_k, float), np.asarray(tau_ps, float)
    if (t.ndim != 1 or t.shape != tau.shape or len(np.unique(t)) != len(t)
            or not np.isfinite([t, tau]).all() or not np.isfinite(cooling_rate_k_ps)
            or min(t) <= 0 or min(tau) <= 0 or cooling_rate_k_ps <= 0 or len(windows) < 2):
        raise ValueError("Supply distinct temperatures, positive times and two or more windows.")
    rows = []
    for lo, hi in windows:
        include = (t >= lo) & (t <= hi)
        if include.sum() < 4 or include.all():
            raise ValueError("Each window requires four fitted temperatures and a held-out point.")
        def model(tc):
            x = np.log(t[include]-tc)
            slope, intercept = np.polyfit(x, np.log(tau[include]), 1)
            loss = np.mean((np.log(tau[include])-intercept-slope*x)**2)
            return loss, intercept, -slope
        fit = minimize_scalar(lambda tc: model(tc)[0], bounds=(0., min(t[include])), method="bounded")
        loss, offset, gamma = model(fit.x)
        if not fit.success or gamma <= 0 or np.isclose(fit.x, [0., min(t[include])], atol=1e-5).any():
            raise ValueError("Critical temperature or exponent unresolved in the selected window.")
        hold = ~include & (t > fit.x)
        error = np.log(tau[hold])-offset+gamma*np.log(t[hold]-fit.x)
        rows.append(dict(range_k=[lo, hi], tc_k=fit.x, gamma=gamma, prefactor_ps=np.exp(offset),
                         fit_log_rmse=np.sqrt(loss), holdout_count=int(hold.sum()),
                         holdout_log_rmse=np.sqrt(np.mean(error**2)) if error.size else None,
                         outside_domain_k=t[t <= fit.x]))
    return dict(cooling_rate_k_ps=cooling_rate_k_ps, windows=rows,
                interpretation="extrapolated mode-coupling singularity")


def relaxation_time_fit(temperature_k, times_ps, self_scattering, cooling_rate_k_ps,
                        windows):
    """Fit the first 1/e decays of normalized self scattering at fixed q.

    Require one common, strictly increasing lag grid in ps and one curve
    per temperature. No extrapolation of missing relaxation times.
    """
    t = np.asarray(times_ps, float)
    curves = np.asarray(self_scattering, float)
    if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or min(np.diff(t)) <= 0
            or curves.shape != (len(temperature_k), len(t))
            or not np.isfinite(curves).all() or not np.isfinite(t).all()
            or not np.allclose(curves[:, 0], 1., rtol=0., atol=1e-10)):
        raise ValueError("Supply normalized self scattering on a common lag grid.")
    tau = []
    threshold = np.exp(-1.)
    for row in curves:
        falling = np.flatnonzero(row <= threshold)
        if not len(falling):
            raise ValueError("The time series ends before the 1/e decay.")
        i = falling[0]
        f = (row[i-1]-threshold)/(row[i-1]-row[i])
        tau.append(t[i-1]+f*(t[i]-t[i-1]))
    return dict(tau_ps=tau, **mode_coupling(temperature_k, tau, cooling_rate_k_ps, windows))


def spatial_heat_balance(time_fs, heat_ev, depth_a, temperature_k, interface_a,
                         paths, tolerance, *, area_a2=None, width_a=None,
                         effective_thickness_a=None):
    """Fit a pair of bulk windows on one hot-to-cold path of a fixed slab.

    Supply only bulk bins. Exclude thermostat layers and interfacial bins.
    Temperatures have shape (frames, bins). Fit each material separately.
    For 2D quote a width and declared effective thickness, excluding vacuum.
    The heat ledger is cumulative and positive for injection into atoms.
    """
    x = np.asarray(depth_a, float) - interface_a
    t = np.asarray(temperature_k, float)
    if area_a2 is None:
        if width_a is None or effective_thickness_a is None or not (
                0 < width_a < np.inf and 0 < effective_thickness_a < np.inf):
            raise ValueError("Supply a physical area or a width and effective thickness.")
        area_a2 = width_a*effective_thickness_a
    elif (width_a is not None or effective_thickness_a is not None
          or not 0 < area_a2 < np.inf):
        raise ValueError("Specify only one area convention.")
    if (x.ndim != 1 or t.shape != (len(time_fs), len(x)) or t.shape[0] < 8
            or not np.isfinite(t).all() or not np.isfinite(x).all() or (t <= 0).any()
            or not 0 < tolerance < 1 or (np.diff(x) <= 0).any() or (x == 0).any()
            or min((x < 0).sum(), (x > 0).sum()) < 3):
        raise ValueError("Need at least three sorted bulk bins per side and eight samples.")
    # The y-intercepts are extrapolated temperatures at the dividing surface.
    fits = np.array([[np.polyfit(x[mask], data[:, mask].mean(axis=0), 1)
                      for mask in (x < 0, x > 0)]
                     for data in [t, *np.array_split(t, 2)]])
    gradients = -fits[0, :, 0]
    jumps = fits[:, 0, 1]-fits[:, 1, 1]
    stable = ((gradients > 0).all() and jumps[0] >= 0 and
              np.all(abs(fits[1:, :, 0]+gradients) <= tolerance*gradients)
              and np.all(abs(jumps[1:]-jumps[0]) <= tolerance*abs(jumps[0])))
    result = dict(gradients_k_a=gradients, jumps_k=jumps, paths=paths,
                  area_a2=area_a2, effective_thickness_a=effective_thickness_a,
                  status="unresolved", resistance_m2_k_w=None,
                  conductivity_w_m_k=None, heat_flux_w_m2=None)
    if stable:
        balance = heat_balance(time_fs, heat_ev, area_a2, paths,
                               gradients[0], jumps[0], tolerance)
        if balance["status"] == "candidate":
            flux = balance["heat_flux_w_m2"]
            result.update(status="candidate", heat_flux_w_m2=flux,
                          resistance_m2_k_w=jumps[0]/flux,
                          conductivity_w_m_k=flux/(gradients*1e10))
    return result


def friction_size_series(runs):
    """Fit the log-log force/area exponent on matched stationary sliding runs.

    A sublinear candidate requires decreasing shear stress at fixed nominal
    normal pressure. This is a finite-size diagnostic, not a demonstration
    of thermodynamic-limit superlubricity.
    """
    from scipy.stats import linregress, t

    rows = [kinetic_friction(**record) for record in runs]
    if len(rows) < 3:
        raise ValueError("Supply at least three areas.")
    a = np.array([r["area_a2"] for r in rows])
    p = np.array([r["normal_load_n"] for r in rows])*1e20/a
    if ((np.diff(a) <= 0).any() or not np.allclose(p, p[0], rtol=1e-10, atol=0.)
            or any(r["bath"] != rows[0]["bath"]
                   or r["speed_m_s"] != rows[0]["speed_m_s"]
                   or not np.allclose(r["direction"], rows[0]["direction"],
                                      atol=1e-12, rtol=1e-10) for r in rows)):
        raise ValueError("Match bath, direction, speed and normal pressure at increasing areas.")
    force = np.array([r["opposing_force_n"] for r in rows])
    shear = force*1e20/a
    result = dict(runs=rows, normal_pressure_pa=p[0], shear_pa=shear,
                  force_exponent=None, upper_95=None, status="unresolved")
    if all(r["steady_balance"] for r in rows):
        fit = linregress(np.log(a),np.log(force))
        upper = fit.slope+t.ppf(.95,len(a)-2)*fit.stderr
        candidate = (np.diff(shear)<0).all() and upper < 1
        result.update(force_exponent=fit.slope, upper_95=upper,
                      status="sublinear_candidate" if candidate else "not_sublinear")
    return result
