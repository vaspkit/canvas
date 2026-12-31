"""Observable checks for kinetics. Inputs and outputs are JSON data."""

import numpy as np
from numpy import asarray as arr
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import trapezoid
from scipy.special import logsumexp

from .common import slope
from .registry import discrete, identity, reduction


@identity(
    "verlet_displacement",
    "angstrom",
    "Free center of mass velocity times each elapsed time",
)
def adaptive_lj(p, r):
    dt = np.diff(r["time_fs"])[:, None]
    # Center-of-mass displacement is exact for equal masses under pair forces.
    if len(set(p["structure"]["elements"])) != 1:
        raise ValueError("Requires identical masses")
    return np.diff(arr(r["positions_a"]).mean(1), axis=0), dt * arr(
        p["velocities_m_s"]
    ).mean(0) * 1e-5


@reduction(
    "migration_a",
    "angstrom",
    "Cumulative minimum-image shift after removing mean grain drift",
)
def boundary_motion(p, r):
    def motion(z):
        dz = np.diff(z, axis=0)
        return np.cumsum(np.vstack([np.zeros_like(z[:1]), dz - np.rint(dz)]), axis=0)

    drift = motion(arr(p["fractional_centers"])[:, :, 2]).mean(1, keepdims=True)
    return r["migration_a"], (motion(arr(p["boundary_z"])) - drift) * p["lengths_a"][2]


@identity("mean_count", "chains", "Time average of the retained chain counts")
def chain_ensemble(p, r):
    return r["mean_count"], np.mean(r["count"])


@reduction("dissipation_ev", "eV", "Half sum of mean forward and reverse work")
def compare_switching(p, r):
    def mean_work(records):
        return np.mean([x["cumulative_work_ev"][-1] for x in records])

    return [x["dissipation_ev"] for x in r["schedules"]], [
        (mean_work(s["forward"]) + mean_work(s["reverse"])) / 2 for s in p["protocols"]
    ]


@identity(
    "interval_velocity_m_s", "m/s", "Finite tip advance in angstrom per ps times 100"
)
def crack_front(p, r):
    return r["interval_velocity_m_s"], 100 * np.diff(r["tip_a"]) / np.diff(
        p["times_ps"]
    )


@discrete("onset_step", "index", "First growth at least the required extension")
def crack_onset(p, r):
    steps = []
    for s in p["specimens"]:
        h = s["history"]
        steps.append(
            next(
                i
                for i, x in enumerate(h)
                if x["half_length_a"] >= h[0]["half_length_a"] + p["growth_a"]
            )
        )
    return [x["onset_step"] for x in r["records"]], steps


@identity("speed_m_s", "m/s", "Boundary travel in angstrom per fs times 100000")
def defect_evolution(p, r):
    return r["speed_m_s"], 1e5 * np.diff(r["boundary_shift_a"]) / np.diff(p["time_fs"])


@reduction(
    "incident_m2_s",
    "1/(m^2 s)",
    "Number of injections per surface area and production time",
)
def deposit_lj(p, r):
    a, b = p["structure"]["lattice_a"][:2]
    return r["incident_m2_s"], len(p["injections"]) * 1e35 / (
        np.linalg.norm(np.cross(a, b)) * p["steps"] * p["timestep_fs"]
    )


@identity("haven", "1", "Ratio of tracer to collective directional diffusivity")
def directional_transport(p, r):
    return r["haven"], arr(r["tracer_m2_s"]) / arr(r["collective_m2_s"])


@reduction(
    "interval_ev", "eV", "Neighboring trials before and at the first surviving pair"
)
def displacement_bounds(p, r):
    i = next(i for i, v in enumerate(p["residual_pairs"]) if v > 0)
    if not i:
        raise ValueError("Lower threshold unbracketed")
    return r["interval_ev"], p["energies_ev"][i - 1 : i + 1]


@reduction("mode_overlap_squared", "1", "Squared adjacent normalized projections")
def event_windows(p, r):
    m = arr(p["modes"])
    u = m / np.linalg.norm(m, axis=1, keepdims=True)
    return r["mode_overlap_squared"], np.sum(u[:-1] * u[1:], axis=1) ** 2


@reduction(
    "intercept_cm2_s", "cm^2/s", "Intercept of diffusivity versus reciprocal length"
)
def fit_size_dependence(p, r):
    return r["intercept_cm2_s"], np.polynomial.polynomial.polyfit(
        1 / arr(p["length_a"]), p["diffusion_cm2_s"], 1
    )[0]


@identity(
    "force_exponent", "1", "Regression slope of log opposing force versus log area"
)
def friction_size_series(p, r):
    return r["force_exponent"], slope(
        np.log([x["area_a2"] for x in p["runs"]]),
        np.log([x["opposing_force_n"] for x in r["runs"]]),
    )


@reduction(
    "speeds_m_s", "m/s", "OLS drift on the inclusive time window in angstrom per ps"
)
def glide_mobility(p, r):
    t = arr(p["times_ps"])
    mask = (t >= p["window_ps"][0]) & (t <= p["window_ps"][1])
    return r["speeds_m_s"], slope(t[mask], arr(p["positions_a"]).T[mask]) * 100


@identity(
    "migration_a",
    "angstrom",
    "Migration after subtracting drift using tracked grain IDs",
)
def grain_motion(p, r):
    centers = [
        [arr(x["center_a"]) / p["lengths_a"] for x in frame] for frame in p["frames"]
    ]
    ordered = [[frame[i] for i in ids] for frame, ids in zip(centers, r["track_ids"])]
    return boundary_motion(dict(p, fractional_centers=ordered), r)


@reduction(
    "heat_flux_w_m2", "W/m^2", "Mean absolute heat slope per conducting path and area"
)
def heat_balance(p, r):
    return r["heat_flux_w_m2"], np.mean(
        abs(slope(p["time_fs"], p["heat_ev"]))
    ) * elementary_charge * 1e35 / (p["paths"] * p["area_a2"])


@reduction(
    "rectification", "1", "Relative hot-cold flux difference referenced to reverse flux"
)
def heat_size_scan(p, r):
    return r["rectification"], [
        (x["heat_flux_w_m2"] - y["heat_flux_w_m2"]) / y["heat_flux_w_m2"]
        for x, y in zip(p["forward"], p["reverse"])
    ]


@identity(
    "distinct_m2_s", "m^2/s", "Collective displacement tensor minus tracer tensor"
)
def hopping_channels(p, r):
    return r["distinct_m2_s"], arr(r["collective_m2_s"]) - r["tracer_m2_s"]


@identity(
    "residual_ev",
    "eV/atom",
    "Rankine-Hugoniot balance with reported pressure, volume and energy",
)
def hugoniostat_lj(p, r):
    return hugoniot(dict(p, states=r["states"]), r)


@reduction(
    "residual_ev", "eV/atom", "Rankine-Hugoniot energy change minus compression work"
)
def hugoniot(p, r):
    # Match CANVAS legacy GPa per eV/angstrom^3 exactly.
    pressure, v, e = arr(p["states"]).T
    p0, v0, e0 = p["reference"]
    return r["residual_ev"], e - e0 - (pressure + p0) * (v0 - v) * 0.5 / 160.21766208


@identity(
    "width_k", "K", "Difference between heating and cooling transition temperatures"
)
def hysteresis(p, r):
    return r["width_k"], r["heating_k"] - r["cooling_k"]


@reduction(
    "projected_p",
    "polarization unit",
    "Polarization projection along normalized field direction",
)
def hysteresis_work(p, r):
    return r["projected_p"], arr([x["polarization"] for x in p["rows"]]) @ p[
        "direction"
    ] / np.linalg.norm(p["direction"])


@reduction("core_barrier_ev", "eV", "LJ energy at core radius relative to the cutoff")
def irradiation_lj(p, r):
    x = (p["lj"]["sigma_a"] / p["core_radius_a"]) ** 6
    cutoff = (p["lj"]["sigma_a"] / p["lj"]["cutoff_a"]) ** 6
    return r["core_barrier_ev"], 4 * p["lj"]["epsilon_ev"] * (x - cutoff) * (
        x + cutoff - 1
    )


@reduction(
    "delta_a_ev", "eV", "Integrate negative kinetic energy over log isotope mass"
)
def isotope_fractionation(p, r):
    return r["delta_a_ev"], -trapezoid(
        p["kinetic_a_ev"], np.log(p["masses_amu"]), axis=-1
    )


@identity("dissipation_w", "W", "Work rate of the opposing tangential force")
def kinetic_friction(p, r):
    return r["dissipation_w"], r["opposing_force_n"] * p["speed_m_s"]


@identity(
    "distinct_m2_s", "m^2/s", "Collective displacement tensor minus tracer tensor"
)
def kmc_channels(p, r):
    return hopping_channels(p, r)


@reduction(
    "strain_rate_per_fs", "fs^-1", "Engineering strain increments per output interval"
)
def loading_response(p, r):
    return r["strain_rate_per_fs"], np.diff(
        [x["strain"] for x in p["records"]]
    ) / np.diff([x["time_fs"] for x in p["records"]])


@identity("loss_tangent", "1", "Loss modulus divided by storage modulus")
def periodic_modulus(p, r):
    return r["loss_tangent"], r["loss_gpa"] / r["storage_gpa"]


@identity("energy_error_ev", "eV", "Total energy increment minus boundary work")
def piston_lj(p, r):
    return r["energy_error_ev"], arr(r["energy_ev"]) - r["energy_ev"][0] - arr(
        r["work_ev"]
    )


@discrete(
    "grain_changes", "sites", "Count changed grain assignments after stable relabelling"
)
def plastic_order(p, r):
    labels = arr([x["stable_labels"] for x in r])
    return [sum(x["changed_grain"]) for x in r], np.r_[
        0, np.count_nonzero(np.diff(labels, axis=0), axis=1)
    ]


@reduction(
    "increments_ev",
    "eV",
    "Harmonic spring work at fixed coordinate during each center shift",
)
def pulling_work(p, r):
    x = arr(p["values"])
    x = x[:-1] if p["direction"] == "forward" else x[1:]
    c = arr(p["centers"])
    return r["increments_ev"], p["stiffness"] * np.diff(c) * ((c[:-1] + c[1:]) / 2 - x)


@reduction("tau_ps", "ps", "First interpolated crossing of the self correlation at 1/e")
def relaxation_time_fit(p, r):
    out = []
    for y in p["self_scattering"]:
        j = next(i for i, v in enumerate(y) if v <= np.exp(-1))
        out.append(
            np.interp(
                np.exp(-1), y[j - 1 : j + 1][::-1], p["times_ps"][j - 1 : j + 1][::-1]
            )
        )
    return r["tau_ps"], out


@discrete("samples", "count", "Number of retained samples after equilibration")
def replica_sampling(p, r):
    return r["samples"], p["steps"] - p["equilibration"]


@identity("energy_error_ev", "eV", "Total energy increment minus shear work")
def shear_lj(p, r):
    return piston_lj(p, r)


@identity("speed_m_s", "m/s", "OLS front position slope in angstrom per ps times 100")
def shock_balance(p, r):
    return r["speed_m_s"], slope(p["time_ps"], r["front_a"]) * 100


@discrete("bin_counts", "atoms", "Count atom labels including empty spatial bins")
def spatial_fields(p, r):
    return [x["count"] for x in r["bins"]], np.bincount(
        p["labels"], minlength=len(p["volumes_a3"])
    )


@reduction(
    "heat_flux_w_m2",
    "W/m^2",
    "Absolute fitted heat rate over width times effective thickness",
)
def spatial_heat_balance(p, r):
    return heat_balance(dict(p, area_a2=p["width_a"] * p["effective_thickness_a"]), r)


@reduction(
    "resident_msd_a2",
    "angstrom^2",
    "Squared lateral displacement over continuously resident atoms and all origins",
)
def surface_diffusion(p, r):
    x = arr(p["unwrapped_a"])
    n = np.cross(*arr(p["cell_a"], dtype=float)[:2])
    n /= np.linalg.norm(n)
    lo, hi = p["height_range_a"]
    h = x @ n
    keep = ((h >= lo) & (h <= hi)).all(axis=0)
    if not keep.any():
        raise ValueError("No continuous residents for an MSD comparison")
    proj = x[:, keep] @ (np.eye(3) - np.outer(n, n))
    msd = [0.0]
    for k in range(1, len(x)):
        msd.append(np.mean(np.sum((proj[k:] - proj[:-k]) ** 2, axis=-1)))
    return r["diagnostic"]["msd_a2"], msd


@reduction(
    "signed_work_gpa",
    "GPa",
    "Oriented trapezoidal integral of stress along strain history",
)
def switching_history(p, r):
    return r["signed_work_gpa"], trapezoid(p["stress_gpa"], p["strain"])


@identity(
    "population",
    "atoms",
    "Mobile, trapped and escaped populations conserve initial loading",
)
def thermal_desorption(p, r):
    return arr(r["mobile"]) + np.sum(r["trapped"], axis=1) + r["escaped"], np.full(
        len(p["temperature_k"]), sum(p["initial"])
    )


@identity(
    "stationary_probabilities",
    "1",
    "Boltzmann site probabilities on the retained network",
)
def tracer_network(p, r):
    logw = (
        -arr([x["site_energy_eV"] for x in r["nodes"]])
        * elementary_charge
        / (Boltzmann * p["temperature_k"])
    )
    return r["stationary_probabilities"], np.exp(logw - logsumexp(logw))


@discrete(
    "partition_per_frame",
    "exact",
    "Unique track per group and persistent IDs for unchanged membership",
)
def track_groups(p, r):
    seen = {}
    for frame, ids in zip(p["frames"], r["track_ids"], strict=True):
        if len(set(ids)) != len(frame):
            return 0, 1
        now = {frozenset(x["atom_ids"]): i for x, i in zip(frame, ids, strict=True)}
        if any(now[k] != seen[k] for k in now.keys() & seen.keys()):
            return 0, 1
        seen = now
    return 1, 1


@reduction(
    "work_xyz_j_m2",
    "J/m^2",
    "Componentwise line integral, GPa angstrom equals 0.1 J/m^2",
)
def traction_work(p, r):
    return r["work_xyz_j_m2"], 0.1 * trapezoid(p["traction_gpa"], p["path_a"], axis=0)


@identity("rates_hz", "Hz", "Transition-state rate using each reported barrier")
def wall_kinetics(p, r):
    return r["clean"]["rates_hz"], p["attempt_hz"] * np.exp(
        -arr(r["clean"]["barriers_ev"])
        * elementary_charge
        / (Boltzmann * p["temperature_k"])
    )


@identity(
    "slope_m_s_per_drive",
    "(m/s)/drive",
    "Regression of steady velocities against applied drive",
)
def wall_mobility(p, r):
    rows = [x for x in r["runs"] if x["steady"] and not x["pinned"]]
    return r["slope_m_s_per_drive"], slope(
        [x["drive"] for x in rows], [x["velocity_m_s"] for x in rows]
    )


@identity("residence_ps", "ps", "Time integral of defect contact indicator")
def wall_pinning(p, r):
    return r["defect"]["residence_ps"], trapezoid(
        arr(r["defect"]["contact"], float), p["time_ps"]
    )


@identity("equilibrium_angle_deg", "degree", "Average fitted angle after equilibration")
def wetting_series(p, r):
    return r["equilibrium_angle_deg"], np.mean(
        [
            x["angle_deg"]
            for x in r["frames"]
            if x["time_ps"] >= p["equilibrium_start_ps"]
        ]
    )


@reduction(
    "directional_overlap",
    "1",
    "Directional histogram intersection equals one minus total variation",
)
def window_coverage(p, r):
    def distribution(x):
        counts = np.histogram(x, p["edges"])[0]
        return counts / counts.sum()

    return r["directional_overlap"], [
        1 - np.linalg.norm(distribution(f) - distribution(b), ord=1) / 2
        for f, b in zip(p["forward"], p["reverse"])
    ]


@reduction("mean_interaction_ev_a_ps", "eV Å/ps", "Direct time mean of W v")
def heat_spectrum(p, r):
    w = arr(p["virial_ev"])
    v = arr(p["velocity_m_s"]) * .01
    return np.sum(r["current_ev_a_ps_per_thz"], 0) * r["bin_width_thz"], (
        w @ v[..., None]
    ).sum(1).mean(0)[:, 0]


@reduction("summed_w_m_k", "W/(m K)", "All-origin dot products and direct trapezoids")
def modal_heat(p, r):
    j = arr(r["heat_current_ev_a_ps"])
    lags = np.arange(p["max_lag"] + 1)
    acf = arr([np.sum(j[:len(j)-i] * j[i:]) / (len(j)-i) for i in lags])
    factor = (100*elementary_charge)**2 * p["interval_fs"] * 1e-15 / (
        3 * Boltzmann * p["temperature_k"]**2 * p["volume_a3"] * 1e-30
    )
    return r["summed_w_m_k"], np.r_[0., np.cumsum(acf[1:] + acf[:-1]) * .5 * factor]
