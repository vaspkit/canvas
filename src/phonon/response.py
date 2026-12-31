"""Harmonic optical activities and coherent one-phonon energy-loss lines."""

import numpy as np
import periodictable

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, HBAR_PLANCK_EV_PER_THZ
from canvas.phonon.adp import AtomicDisplacementEngine


def _stokes(frequency, temperature):
    """Return n+1 for positive cyclic frequencies, including the T=0 limit."""
    if not temperature:
        return np.ones_like(frequency)
    x = frequency * HBAR_PLANCK_EV_PER_THZ / (temperature * BOLTZMANN_CONSTANT_EV_K)
    return -1 / np.expm1(-x)


def _optical(solver, params, derivatives=None):
    """Compute response derivatives along mass-normalized Gamma eigenvectors."""
    freq, basis = solver.solve_eigenvalues(np.zeros(3))
    sites = solver.num_prim
    displacements = basis.T.reshape(-1, sites, 3) / np.sqrt(
        solver._masses()[None, :, None]
    )
    active = freq > 1e-4
    data = dict(gamma_thz=freq)
    if params["calculate_ir"]:
        charges = np.einsum("aij,saj->si", solver.nac.born, displacements)
        data["mode_charge"] = charges
        data["ir"] = np.where(active, np.sum(abs(charges) ** 2, axis=1), 0.0)
    if derivatives is not None and params["raman_file"]:
        raise ValueError("Choose one Raman derivative source.")
    if derivatives is not None or params["raman_file"]:
        rows = (np.asarray(derivatives, float) if derivatives is not None
                else np.loadtxt(params["raman_file"], ndmin=2))
        if rows.shape != (3 * sites, 9) or not np.isfinite(rows).all():
            raise ValueError("raman_file requires 3N finite rows of nine derivatives.")
        derivative = rows.reshape(sites, 3, 3, 3)
        if not np.allclose(derivative, derivative.swapaxes(-2, -1), atol=1e-8, rtol=0):
            raise ValueError("Polarizability derivatives must be symmetric.")
        if not np.allclose(derivative.sum(0), 0, atol=1e-6, rtol=0):
            raise ValueError(
                "Polarizability derivatives violate translation invariance."
            )
        tensors = np.einsum("saj,ajkl->skl", displacements, derivative)
        mean = tensors.trace(axis1=1, axis2=2) / 3
        deviation = tensors - mean[:, None, None] * np.eye(3)
        activity = 45 * abs(mean) ** 2 + 10.5 * np.sum(abs(deviation) ** 2, axis=(1, 2))
        laser = 299792.458 / params["laser_wavelength_nm"]
        mask = active & (freq < laser)
        weight = np.zeros_like(freq)
        nu = freq[mask]
        weight[mask] = (
            activity[mask]
            * (1 - nu / laser) ** 4
            * _stokes(nu, params["temperature_k"])
            / nu
        )
        data.update(
            raman_tensor=tensors,
            raman_activity=np.where(active, activity, 0.0),
            raman=weight,
        )
    return data


def _scattering(solver, params, mesh):
    """Compute coherent creation weights in reduced units, including Debye-Waller."""
    primitive = solver.fc.primitive
    temp = params["temperature_k"]
    points = np.reshape(params["scattering_qpoints"], (-1, 3))
    vectors = points @ primitive.reciprocal_lattice
    atoms = [periodictable.elements.symbol(el) for el in primitive.elements]
    neutron = np.asarray([atom.neutron.b_c for atom in atoms], float)
    if not np.isfinite(neutron).all():
        raise ValueError("Missing coherent neutron lengths for the selected species.")
    xray = np.array([atom.xray.f0(np.linalg.norm(vectors, axis=1)) for atom in atoms]).T
    if not np.isfinite(xray).all():
        raise ValueError("X-ray form factor unavailable at the requested momentum.")
    adp = AtomicDisplacementEngine(solver, mesh).compute_adp_tensors([temp])["U_cart"][
        0
    ]
    dw = np.exp(-0.5 * np.einsum("qi,aij,qj->qa", vectors, adp, vectors))
    phase = np.exp(2j * np.pi * (points @ primitive.frac_coords.T))
    prefactor = dw * phase / np.sqrt(2 * solver._masses())
    shape = (len(points), solver.dim)
    freq, ins, ixs = np.empty(shape), np.zeros(shape), np.zeros(shape)
    for i, vector in enumerate(vectors):
        freq[i], basis = solver.solve_eigenvalues(vector)
        if freq[i].min() < -1e-4:
            raise ValueError("One-phonon intensities require stable modes.")
        valid = freq[i] > 1e-4
        nu = freq[i, valid]
        modes = basis[:, valid].T.reshape(len(nu), solver.num_prim, 3)
        amplitude = (modes.conj() @ vector) * prefactor[i]
        factor = _stokes(nu, temp) / nu
        ins[i, valid] = abs(amplitude @ neutron) ** 2 * factor
        ixs[i, valid] = abs(amplitude @ xray[i]) ** 2 * factor
    return dict(
        momentum=points,
        scattering_thz=freq,
        ins=ins,
        ixs=ixs,
        debye_waller=dw,
        neutron_fm=neutron,
        xray_e=xray,
    )


def analyze_response(engine, solver, prefix):
    """Export line weights before any plotting or broadening."""
    params = engine.params
    if not all(solver.fc.primitive.pbc):
        raise ValueError("Bulk optical and one-phonon responses require 3D PBC.")
    data = dict(temperature_k=params["temperature_k"])
    raw = None
    if params.get("raman_steps") is not None:
        scans = raman_derivatives(
            solver.fc.primitive, engine.potential, params["raman_steps"]
        )["scans"]
        # Preserve each signed derivative before applying the existing symmetry
        # and translation checks. A failed scan remains available for diagnosis.
        np.savez(prefix + "raman_scans.npz", **{
            key: np.asarray([scan[key] for scan in scans]) for key in scans[0]
        })
        raw = scans[0]["rows_a2"]
    if params["calculate_ir"] or params["raman_file"] or raw is not None:
        data.update(_optical(solver, params, derivatives=raw))
        if params.get("optical_resolution_thz") is not None:
            data["optical_fwhm_thz"] = params["optical_resolution_thz"]
        if params.get("optical_polarizations") is not None:
            pairs = np.reshape(params["optical_polarizations"], (-1, 2, 3))
            temperatures = params.get("optical_temperatures") or [data["temperature_k"]]
            data.update(optical_polarizations=pairs, optical_temperatures=temperatures)
            # [temperature, frequency group, polarization pair]. Sum intensities
            # within multiplets before comparing different eigenvector gauges.
            groups = [_polarized(data, dict(params, temperature_k=t), pairs[:, 0],
                                 pairs[:, 1], params.get("optical_resolution_thz"))
                      ["groups"] for t in temperatures]
            data["optical_group_thz"] = [g["frequency_thz"].mean() for g in groups[0]]
            for key in ("raman", "ir"):
                if key in data:
                    data["polarized_" + key] = np.asarray(
                        [[g[key] for g in rows] for rows in groups]
                    ).reshape(len(temperatures), len(groups[0]), len(pairs))
    if params["scattering_qpoints"] is not None:
        data.update(_scattering(solver, params, engine.mesh))
    np.savez(prefix + "response.npz", **data)
    if "gamma_thz" in data:
        keys = [k for k in ("gamma_thz", "ir", "raman_activity", "raman") if k in data]
        np.savetxt(
            prefix + "optical.dat",
            np.column_stack([data[k] for k in keys]),
            header=" ".join(keys),
        )
    if "ins" in data:
        rows = np.column_stack(
            (
                np.repeat(data["momentum"], solver.dim, axis=0),
                data["scattering_thz"].ravel(),
                data["ins"].ravel(),
                data["ixs"].ravel(),
            )
        )
        np.savetxt(prefix + "inelastic.dat", rows, header="Q1 Q2 Q3 THz INS IXS")
    if params.get("auto_plot", True):
        from canvas.phonon.mode_plots import response_plots

        response_plots(data, prefix, engine.smearing)
    return data


def raman_derivatives(struct, potential, steps_a, *, output_file=None):
    """Differentiate electronic polarizability volume at zero field (Å²)."""
    from scipy.constants import epsilon_0, elementary_charge

    steps = np.asarray(steps_a, float)
    if (steps.ndim != 1 or len(np.unique(steps)) < 2 or not np.isfinite(steps).all()
            or np.any(steps <= 0)):
        raise ValueError("Supply two or more distinct positive displacement steps.")
    if not hasattr(potential, "electric_response") or np.any(potential.electric_field):
        raise ValueError("A zero-field electronic response backend is required.")

    def alpha(displacement):
        image = struct.copy()
        image.cartesian_coords = struct.cartesian_coords + displacement
        response = potential.electric_response(image, tensors=True)
        if all(image.pbc) and "dielectric" in response:
            value = image.volume*(np.asarray(response["dielectric"])-np.eye(3))/(4*np.pi)
        elif not all(image.pbc) and "polarizability_e_a2_v" in response:
            value = (np.asarray(response["polarizability_e_a2_v"])
                     * (elementary_charge*1e10/(4*np.pi*epsilon_0)))
        else:
            raise ValueError("Born charges alone cannot provide the electronic polarizability.")
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise ValueError("Require a finite electronic response tensor.")
        return value

    scans = []
    for h in sorted(steps):
        rows = []
        for i in range(3*struct.num_atoms):
            shift = np.zeros((struct.num_atoms, 3))
            shift.flat[i] = h
            rows.append((alpha(shift)-alpha(-shift))/(2*h))
        raw = np.asarray(rows)
        scans.append(dict(step_a=h, rows_a2=raw.reshape(-1, 9),
                          asymmetry_a2=float(abs(raw-raw.transpose(0, 2, 1)).max()),
                          translation_a2=float(abs(raw.reshape(-1, 3, 9).sum(0)).max())))
    selected = scans[0]["rows_a2"]
    for scan in scans:
        scan["max_change_a2"] = float(abs(scan["rows_a2"]-selected).max())
    if output_file is not None:
        with open(output_file, "x", encoding="utf-8") as stream:
            np.savetxt(stream, selected, header="d(alpha_volume)/du [angstrom^2] atom xyz ; xx xy xz yx yy yz zx zy zz")
    return dict(scans=scans, rows_a2=selected, elements=list(struct.elements))


def polarized_lines(solver, params, incoming, outgoing, *, derivatives=None,
                    resolution_thz=None):
    """Return grouped polarized Gamma activities for matched linear polarization pairs."""
    a, b = [np.atleast_2d(np.asarray(v, float)) for v in (incoming, outgoing)]
    if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a)
            or not np.isfinite([a, b]).all()
            or not np.allclose(np.linalg.norm([a, b], axis=2), 1.)):
        raise ValueError("Supply pairs of unit Cartesian polarization vectors.")
    if resolution_thz is not None and (not np.isfinite(resolution_thz) or resolution_thz <= 0):
        raise ValueError("Use a positive experimental resolution in THz.")
    data = _optical(solver, params, derivatives=derivatives)
    return _polarized(data, params, a, b, resolution_thz)


def _polarized(data, params, a, b, resolution_thz):
    """Project a previously calculated Gamma response without another solve."""
    from .mode_analysis import _groups

    freq = data["gamma_thz"]
    out = dict(gamma_thz=freq, resolution_thz=resolution_thz, groups=[])
    if "raman_tensor" in data:
        out["raman_tensor"] = data["raman_tensor"]
    for ids in _groups(freq, 1e-4):
        if freq[ids].min() <= 1e-4:
            continue
        row = dict(modes=ids+1, frequency_thz=freq[ids])
        if "mode_charge" in data:
            row["ir"] = (abs(a @ data["mode_charge"][ids].T)**2).sum(axis=1)
        if "raman_tensor" in data:
            amp = np.einsum("ai,mij,aj->am", b, data["raman_tensor"][ids], a)
            nu = freq[ids]
            laser = 299792.458/params["laser_wavelength_nm"]
            row["raman"] = abs(amp)**2 @ (np.maximum(1-nu/laser, 0)**4
                                         * _stokes(nu, params["temperature_k"])/nu)
        out["groups"].append(row)
    return out


def richardson_raman(scans):
    """Cancel the quadratic central-difference error using two matched raw scans."""
    if len(scans) != 2:
        raise ValueError("Supply two central-difference tables for the same cell and axes.")
    fine, coarse = sorted(scans, key=lambda r: r["step_a"])
    h, step = fine["step_a"], coarse["step_a"]
    a, b = [np.asarray(s["rows_a2"], float) for s in (fine, coarse)]
    if (not np.isfinite([h, step]).all() or h <= 0 or not np.isclose(step, 2*h, rtol=1e-9, atol=0)
            or a.ndim != 2 or not len(a) or a.shape[1] != 9 or len(a) % 3
            or a.shape != b.shape or not np.isfinite([a,b]).all()):
        raise ValueError("Require 3N by 9 finite tables at h and 2h.")
    rows = (4*a-b)/3
    tensor = rows.reshape(-1, 3, 3)
    return dict(rows_a2=rows, step_a=h, coarse_step_a=step,
                correction_max_a2=float(abs(rows-a).max()),
                asymmetry_a2=float(abs(tensor-tensor.transpose(0, 2, 1)).max()),
                translation_a2=float(abs(rows.reshape(-1, 3, 9).sum(0)).max()))


def optical_series(records, polarization_pairs, temperatures_k, *,
                   laser_wavelength_nm, resolution_thz):
    """Project separately computed strained Gamma responses on common axes.

    Each source names its own strain, signed frequency vector, Raman tensors
    (angstrom per sqrt(amu)) or mode charges (e per sqrt(amu)). Report
    positive optical multiplet sums, without inferring strain derivatives
    by following individual columns across crossings.
    """
    axes = np.asarray(polarization_pairs, float)
    t = np.asarray(temperatures_k, float)
    if (not records or axes.ndim != 3 or axes.shape[1:] != (2, 3) or not len(axes)
            or not np.allclose(np.linalg.norm(axes, axis=-1), 1., rtol=0, atol=1e-8)
            or t.ndim != 1 or not len(t) or t[0] < 0 or np.any(np.diff(t) <= 0)
            or not np.isfinite(t).all() or min(resolution_thz, laser_wavelength_nm) <= 0
            or not np.isfinite([resolution_thz, laser_wavelength_nm]).all()):
        raise ValueError("Supply unit axes, temperatures, positive FWHM and wavelength.")
    rows = []
    for sample in records:
        strain, freq = [np.asarray(sample[k], float) for k in ("strain", "gamma_thz")]
        if (not sample["source"] or strain.shape != (3, 3)
                or not np.isfinite(strain).all()
                or not np.allclose(strain, strain.T, atol=1e-10, rtol=0)
                or np.linalg.eigvalsh(strain).min() <= -1.
                or freq.ndim != 1 or not len(freq) or not np.isfinite(freq).all()
                or np.any(np.diff(freq) < 0)):
            raise ValueError("Match strain to an ordered finite Gamma spectrum.")
        data = dict(gamma_thz=freq)
        for name, shape in [("raman_tensor", (3, 3)), ("mode_charge", (3,))]:
            if name not in sample:
                continue
            value = np.asarray(sample[name], complex)
            if value.shape != (len(freq), *shape) or not np.isfinite(value).all():
                raise ValueError("Provide one response per Gamma mode.")
            if name == "raman_tensor" and not np.allclose(
                    value, value.swapaxes(-1, -2), atol=1e-8, rtol=0):
                raise ValueError("Expected symmetric Raman tensors.")
            data[name] = value
        if len(data) == 1:
            raise ValueError("Supply Raman tensors or mode charges.")
        groups = []
        for temp in t:
            options = dict(temperature_k=temp, laser_wavelength_nm=laser_wavelength_nm)
            lines = _polarized(data, options, axes[:, 0], axes[:, 1], resolution_thz)
            groups.append(lines["groups"])
        rows.append(dict(source=sample["source"], strain=strain,
                         gamma_thz=freq, groups_by_temperature=groups))
    return dict(samples=rows, polarization_pairs=axes, temperatures_k=t,
                laser_wavelength_nm=laser_wavelength_nm, fwhm_thz=resolution_thz)
