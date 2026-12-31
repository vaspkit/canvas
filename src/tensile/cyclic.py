"""Imposed-strain MD and analysis of signed mechanical histories."""
import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA


def strain_md(structure, potential, strain, *, axis, steps_per_hold,
              temperature_k, timestep_fs, friction_per_fs, seed):
    """Affine Cartesian strain increments followed by fixed-cell Langevin holds."""
    from canvas.md.initialization import thermalize_velocities
    from canvas.md.nvt import LangevinNVT

    x = np.asarray(strain, float)
    if (x.ndim != 1 or len(x) < 2 or x[0] != 0 or np.any(x <= -1.) or not np.isfinite(x).all()
            or type(axis) is not int or axis not in (0,1,2)
            or type(steps_per_hold) is not int or steps_per_hold < 1
            or not 0 < temperature_k < np.inf or not 0 < timestep_fs < np.inf
            or not 0 < friction_per_fs < np.inf or not all(structure.pbc)
            or not np.all(structure.selective_mask)):
        raise ValueError("Use free bulk atoms, finite strain from zero and positive Langevin settings")
    s = structure.copy()
    init_seed, bath_seed = np.random.SeedSequence(seed).generate_state(2)
    thermalize_velocities(s, temperature_k, exact_temperature=True, seed=int(init_seed))
    md = LangevinNVT(s, potential, timestep_fs, temperature_k, friction_per_fs, True, int(bath_seed))
    records = []
    previous = 0.
    for index, value in enumerate(x):
        factor = (1.+value)/(1.+previous)
        md.positions[:, axis] *= factor
        md.cell[:, axis] *= factor
        if index:
            md.compute_forces()
        stress, temp = [], []
        for _ in md.irun(steps_per_hold):
            sigma = -md.get_pressure_tensor_ev_ang3()[axis, axis]
            stress.append(float(sigma*EV_PER_ANGSTROM_CUBED_TO_GPA))
            temp.append(md.get_temperature())
        records.append(dict(time_fs=md.time_fs, strain=float(value),
                            mean_rate_per_fs=float((value-previous)/(steps_per_hold*timestep_fs)),
                            stress_gpa=float(np.mean(stress)), temperature_k=float(np.mean(temp)),
                            stress_series_gpa=stress))
        previous = value
    forces = np.array([r["stress_gpa"] for r in records])
    work = np.diff(x)*(forces[1:]+forces[:-1])*.5
    return dict(records=records, structure=s, timestep_fs=timestep_fs, seed=seed,
                hold_fs=steps_per_hold*timestep_fs, bath_k=temperature_k,
                friction_per_fs=friction_per_fs,
                loading_work_gpa=float(work[np.diff(x)>0].sum()),
                unloading_work_gpa=float(work[np.diff(x)<0].sum()))


def stress_md(structure, potential, stress_gpa, *, steps_per_hold, temperature_k,
              timestep_fs, taut_fs, taup_fs, seed):
    """Normal tension steps with the two lateral lattice vectors fixed.

    MTK uses positive pressure for compression. Preserve thermostat and
    barostat momenta between holds. Strain uses the original normal repeat.
    """
    from canvas.constants import GPA_TO_EV_PER_ANGSTROM_CUBED
    from canvas.md.initialization import thermalize_velocities
    from canvas.md.npt import IsotropicMTKNPT

    loads = np.asarray(stress_gpa, float)
    if (loads.ndim != 1 or not loads.size or not np.isfinite(loads).all()
            or type(steps_per_hold) is not int or steps_per_hold < 1
            or not all(structure.pbc) or not np.all(structure.selective_mask)):
        raise ValueError("Use free bulk atoms, finite loads and a positive hold")
    s = structure.copy()
    thermalize_velocities(s, temperature_k, exact_temperature=True, seed=seed)
    n = s.lattice[2]/np.linalg.norm(s.lattice[2])
    height = s.lattice[2] @ n
    md = IsotropicMTKNPT(s, potential, timestep_fs, temperature_k, -loads[0],
                         taut_fs, taup_fs, cell_mode="normal")
    rows = []
    for load in loads:
        md.target_p_ev_ang3 = -load*GPA_TO_EV_PER_ANGSTROM_CUBED
        for _ in md.irun(steps_per_hold):
            stress = -(n @ md.get_pressure_tensor_ev_ang3() @ n)
            rows.append(dict(time_fs=md.time_fs, target_gpa=float(load),
                             stress_gpa=float(stress*EV_PER_ANGSTROM_CUBED_TO_GPA),
                             temperature_k=float(md.get_temperature()),
                             strain=float(md.cell[2] @ n/height - 1)))
    return dict(records=rows, structure=s, hold_fs=timestep_fs*steps_per_hold,
                seed=seed, axis=n)


def periodic_modulus(time, strain, stress_gpa, *, period, discard_cycles):
    """Least-squares first harmonic on complete cycles after discarded transients."""
    t, x, y = [np.asarray(a, float) for a in (time, strain, stress_gpa)]
    if (t.ndim != 1 or len(t) < 3 or t.shape != x.shape or t.shape != y.shape
            or not np.isfinite([t,x,y]).all() or not 0 < period < np.inf
            or not np.all(np.diff(t)>0.) or not np.allclose(np.diff(t),t[1]-t[0])
            or type(discard_cycles) is not int or discard_cycles < 0):
        raise ValueError("Require equally spaced samples and a positive period")
    count = period/(t[1]-t[0])
    n = round(count)
    cycles = len(t)//n-discard_cycles if n else 0
    if n < 8 or abs(n-count) > 1.e-6 or cycles < 2:
        raise ValueError("Need at least two full retained cycles at eight or more samples per period")
    phase = 2*np.pi*np.arange(n)/n
    basis = np.array([np.sin(phase), np.cos(phase)])

    def amplitude(signal):
        parts = signal[n*discard_cycles:n*(discard_cycles+cycles)].reshape(-1, n)
        coeff = (2./n)*parts @ basis.T
        return coeff[:,0]+1j*coeff[:,1]

    a, b = amplitude(x), amplitude(y)
    if np.min(abs(a)) < 1.e-14:
        raise ValueError("No driving strain at the requested frequency")
    modulus = b/a
    storage, loss = float(modulus.real.mean()), float(modulus.imag.mean())
    return dict(storage_gpa=storage, loss_gpa=loss,
                loss_tangent=loss/storage if storage > 0 else None,
                work_per_cycle_gpa=(np.pi*modulus.imag*abs(a)**2).tolist(),
                retained_cycles=cycles, samples_per_cycle=n,
                cycle_spread_gpa=float(np.std(modulus)))


def master_curve(spectra, *, reference_k):
    """Shift dynamic moduli using common storage-modulus anchors.

    Each stationary, monotone frequency sweep has T [K], f [Hz] and
    storage/loss moduli [GPa]. Estimate log(a_T) from overlapping storage
    values and compare both components at f_reduced = a_T f. Keep every
    measured frequency and flag extrapolation by exclusion from the RMSE.
    No vertical shift or time-temperature equivalence is assumed.
    """
    def sweep(item):
        t = item["temperature_k"]
        x, real, imag = (np.asarray(item[key], float) for key in
                         ("frequency_hz", "storage_gpa", "loss_gpa"))
        if (not 0 < t < np.inf or x.ndim != 1 or len(x) < 3
                or x.shape != real.shape or x.shape != imag.shape
                or not np.isfinite([x, real, imag]).all()
                or np.any(x <= 0.) or np.any(np.diff(x) <= 0.)
                or np.any(np.diff(real) <= 0.)):
            raise ValueError("Require increasing frequency and storage at each temperature")
        return t, np.log(x), real, imag

    curves = [sweep(row) for row in spectra]
    lookup = {t: (x, a, b) for t, x, a, b in curves}
    if len(curves) != len(lookup) or reference_k not in lookup:
        raise ValueError("Use unique temperatures including the reference")
    x0, a0, b0 = lookup[reference_k]
    results = []
    for temp, x, a, b in curves:
        anchors = (a >= a0[0]) & (a <= a0[-1])
        if anchors.sum() < 2:
            raise ValueError("Require at least two overlapping storage levels")
        offsets = np.interp(a[anchors], a0, x0)-x[anchors]
        delta = np.median(offsets)
        z = x+delta
        inside = (z >= x0[0]-1.e-12) & (z <= x0[-1]+1.e-12)
        if inside.sum() < 2:
            raise ValueError("Insufficient overlap after the horizontal shift")
        residual = np.array([v[inside]-np.interp(z[inside], x0, ref)
                             for v, ref in ((a, a0), (b, b0))])
        results.append(dict(temperature_k=temp, shift_factor=float(np.exp(delta)),
                            reduced_hz=np.exp(z), storage_gpa=a, loss_gpa=b,
                            log_shift_spread=float(np.std(offsets)),
                            overlap_indices=np.flatnonzero(inside),
                            rmse_gpa=np.sqrt(np.mean(residual**2, axis=1))))
    return dict(reference_k=reference_k, curves=results)


def relaxation_spectrum(time_ps, modulus_gpa, tau_ps, *, penalties):
    """Fit G(t)=G∞+sum_i g_i exp(-t/τ_i) with g_i and G∞ nonnegative.

    Penalties regularize the first difference of adjacent mode weights.
    Output is discrete weights, not density per logarithmic time.
    """
    from scipy.optimize import nnls

    time, y, tau = map(lambda x: np.asarray(x, float), (time_ps, modulus_gpa, tau_ps))
    if (any(a.ndim != 1 or not len(a) or not np.isfinite(a).all()
            for a in (time, y, tau)) or time.shape != y.shape
            or np.any(np.diff(time) <= 0) or np.any(np.diff(tau) <= 0)
            or time[0] < 0 or tau[0] <= 0 or not len(penalties)):
        raise ValueError("Use ordered times, positive relaxation times and finite moduli")
    design = np.column_stack((np.ones(len(time)), np.exp(-time[:, None]/tau)))
    difference = np.diff(np.eye(len(tau)+1)[1:], axis=0)
    fits = []
    for penalty in penalties:
        if not 0 <= penalty < np.inf:
            raise ValueError("Use finite nonnegative penalties")
        augmented = np.vstack((design, np.sqrt(penalty)*difference))
        weights, _ = nnls(augmented, np.r_[y, np.zeros(len(difference))])
        pred = design @ weights
        fits.append(dict(penalty=penalty, plateau_gpa=weights[0],
                         weights_gpa=weights[1:], predicted_gpa=pred,
                         rmse_gpa=float(np.sqrt(np.mean((y-pred)**2))),
                         rank=int(np.linalg.matrix_rank(design))))
    return dict(tau_ps=tau, fits=fits)


def switching_history(strain, stress_gpa, variant, *, pristine_stress_gpa):
    """Compare state assignments and strengths on the same ordered input strain path."""
    x, y, reference = (np.asarray(a, float) for a in (strain, stress_gpa, pristine_stress_gpa))
    labels = np.asarray(variant)
    if (x.ndim != 1 or len(x) < 2 or labels.shape != x.shape or y.shape != x.shape
            or reference.shape != x.shape or not np.isfinite([x,y,reference]).all()):
        raise ValueError("Use paired ordered strain paths and one variant per frame")
    switches = np.flatnonzero(labels[1:] != labels[:-1])+1
    closed = bool(np.isclose(x[-1], x[0]))
    return dict(switch_indices=switches.tolist(),
                recovered_variant=bool(labels[0] == labels[-1]) if closed else None,
                signed_work_gpa=float(np.sum(np.diff(x)*(y[1:]+y[:-1])/2)),
                peak_change_gpa=float(y.max()-reference.max()))


def defect_cycles(cycles, defect_ids, *, sample, size):
    """Compare stable defect IDs sampled at the same phase of each cycle."""
    if (len(cycles) < 2 or len(cycles) != len(defect_ids)
            or any(type(i) is not int or i < 0 for i in cycles)
            or np.any(np.diff(cycles) <= 0) or not sample or not size):
        raise ValueError("Supply increasing cycle IDs, sample identity and size")
    sets = [set(s) for s in defect_ids]
    rows = []
    for cycle, old, new in zip(cycles[1:], sets, sets[1:]):
        rows.append(dict(cycle=cycle, appeared=len(new-old), disappeared=len(old-new),
                         persistent=len(old & new), change_from_start=len(new)-len(sets[0])))
    return dict(sample=sample, size=size, rows=rows)


def loading_response(records, *, control, modulus_gpa=None, offset=.002):
    """Resolve loading work, constant setpoint windows and offset yield.

    Records use tension-positive GPa, engineering strain and elapsed fs.
    Window slopes describe the measured hold only. A constant setpoint
    alone does not establish steady-state material response. Cycles count
    completed one-sided excursions back to the initial control value.
    """
    if control not in ("strain", "stress") or len(records) < 2:
        raise ValueError("Provide a strain or stress history with at least two points")
    t, x, y = (np.array([row[key] for row in records], float)
               for key in ("time_fs", "strain", "stress_gpa"))
    drive = x if control == "strain" else np.array(
        [row["target_gpa"] for row in records], float)
    if (t.ndim != 1 or not np.isfinite([t, x, y, drive]).all()
            or np.any(np.diff(t) <= 0) or np.any(x <= -1)):
        raise ValueError("Require ordered, finite loading data and positive lengths")
    dx = np.diff(x)
    work = dx * (y[:-1] + y[1:]) / 2
    holds = []
    for idx in np.split(np.arange(len(t)), np.flatnonzero(np.diff(drive)) + 1):
        if len(idx) < 2:
            continue
        dt = t[idx] - t[idx].mean()
        holds.append(dict(
            start_fs=float(t[idx[0]]), duration_fs=float(np.ptp(t[idx])),
            target=float(drive[idx[0]]),
            strain_rate_per_fs=float(dt @ x[idx] / (dt @ dt)),
            stress_rate_gpa_per_fs=float(dt @ y[idx] / (dt @ dt)),
        ))
    proof = None
    if modulus_gpa is not None:
        if (control != "strain" or not 0 < modulus_gpa < np.inf
                or not 0 < offset < np.inf):
            raise ValueError("Use positive elastic modulus and offset under strain control")
        # First tensile branch intersection with sigma0 + E*(eps-eps0-offset).
        residual = y - y[0] - modulus_gpa * (x - x[0] - offset)
        for i, step in enumerate(dx):
            if step <= 0:
                break
            if residual[i] > 0 >= residual[i+1]:
                f = residual[i] / (residual[i] - residual[i+1])
                proof = dict(strain=float(x[i] + f * step),
                             stress_gpa=float(y[i] + f * (y[i+1] - y[i])),
                             rate_per_fs=float(step / (t[i+1] - t[i])))
                break
    cycles = np.count_nonzero((drive[1:] == drive[0]) & (drive[:-1] != drive[0]))
    return dict(control=control, cycles=int(cycles), holds=holds,
                strain_rate_per_fs=(dx / np.diff(t)).tolist(), proof=proof,
                loading_work_gpa=float(work[dx > 0].sum()),
                unloading_work_gpa=float(work[dx < 0].sum()))


def fatigue_series(samples):
    """Count local defect birth, healing and persistence at equal cycle phase.

    Each independent sample supplies a number of sites, ordered cycles
    and defect site IDs per cycle. Standard errors use independent samples
    within the same size, never the correlated cycles of one sample.
    """
    groups, seen = {}, set()
    if not samples:
        raise ValueError("Supply at least one independent sample")
    for row in samples:
        label, n = row["sample"], row["size"]
        if (label in seen or type(n) is not int or n <= 0
                or row["cycles"] != samples[0]["cycles"]):
            raise ValueError("Use unique sample IDs, positive site counts and paired cycles")
        seen.add(label)
        if any(len(set(ids)) != len(ids) or len(ids) > n for ids in row["defect_ids"]):
            raise ValueError("Use at most one defect per site per cycle")
        groups.setdefault(n, []).append(defect_cycles(**row))
    results = []
    for n, runs in sorted(groups.items()):
        values = np.array([[r["change_from_start"] for r in s["rows"]]
                           for s in runs], float) / n
        sem = (values.std(axis=0, ddof=1) / np.sqrt(len(runs))).tolist() \
            if len(runs) > 1 else None
        results.append(dict(size=n, histories=runs,
                            excess_fraction=values.mean(axis=0).tolist(),
                            standard_error=sem))
    return results
