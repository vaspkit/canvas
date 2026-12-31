"""Energy and diffusion currents in the center-of-mass frame."""

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.fft import irfft, next_fast_len, rfft
from scipy.integrate import cumulative_trapezoid


def correlations(series, lag):
    """C_ab(t) = <x_a(0)x_b(t)> over all possible time origins."""
    n, columns = series.shape
    size = next_fast_len(2 * n - 1)
    spectrum = rfft(series, n=size, axis=0)
    origins = n - np.arange(lag + 1)
    acf = np.empty((lag + 1, columns, columns))
    for a in range(columns):
        cross = spectrum[:, a, None].conj() * spectrum
        acf[:, a] = irfft(cross, n=size, axis=0)[: lag + 1] / origins[:, None]
    return origins, acf


def plane(cell):
    """Orthonormal row basis e1 || first periodic vector, e2 in the plane."""
    a, b = np.asarray(cell.lattice)[np.asarray(cell.pbc, dtype=bool)]
    normal = np.cross(a, b)
    area = np.linalg.norm(normal)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Invalid periodic area")
    first = a / np.linalg.norm(a)
    return np.stack([first, np.cross(normal / area, first)]), area


def constrained_response(current, flows, cell, dt, temperature, lag, thickness):
    """Zero independent mass-flux response for bulk and sheet geometries.

    The symmetric Onsager integral is partitioned into energy (E) and
    species mass (M) blocks. Eliminating the diffusion forces gives
    L_EE - L_EM solve(L_MM, L_ME). Never invert a singular diffusion block.
    The finite-cutoff estimates are diagnostics, not plateau detections.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Heat transport needs nonzero thermal motion")
    if (
        isinstance(lag, bool)
        or not isinstance(lag, (int, np.integer))
        or not 0 <= lag < len(current)
    ):
        raise ValueError("Invalid heat_max_lag")
    sheet = sum(cell.pbc) == 2
    basis, size = plane(cell) if sheet else (np.eye(3), cell.volume)
    d = len(basis)
    series = np.hstack([x @ basis.T for x in (current, *flows.values())])
    origins, acf = correlations(series, lag or len(current) // 2)
    integral = cumulative_trapezoid(acf, dx=dt * 1e-15, axis=0, initial=0.0)
    symmetric = (integral + integral.transpose(0, 2, 1)) / 2
    response = symmetric[:, :d, :d].copy()
    valid = np.ones(len(response), dtype=bool)
    if flows:
        mm = symmetric[:, d:, d:]
        eigen = np.linalg.eigvalsh(mm)
        valid = eigen[:, 0] > 1e-12 * np.maximum(eigen[:, -1], 0.0)
        me = symmetric[valid, d:, :d]
        response[valid] -= me.transpose(0, 2, 1) @ np.linalg.solve(mm[valid], me)
        response[~valid] = np.nan
    # J_E in eV Å/ps. In 2D the denominator is area, never area * vacuum.
    scale = (100 * elementary_charge) ** 2 / (
        Boltzmann * temperature**2 * size * (1e-10) ** d
    )
    data = dict(
        lag_ps=np.arange(len(acf)) * dt * 1e-3,
        origins=origins,
        temperature_k=temperature,
        interval_fs=dt,
        basis_rows=basis,
        energy_current_ev_a_ps=current @ basis.T,
        mass_currents_amu_a_ps={s: a @ basis.T for s, a in flows.items()},
        channels=["energy", *flows],
        correlation_blocks=acf,
        constraint="zero_species_mass_flux" if flows else "center_of_mass",
        resolved_mass_block=valid,
        plateau_status="not_identified",
        reasons=["finite_cutoff_only"] if valid.any() else ["singular_mass_block"],
    )
    if sheet:
        data.update(area_a2=size, cumulative_sheet_w_k=response * scale)
        if thickness:
            data.update(
                effective_thickness_a=thickness,
                cumulative_kappa_w_m_k=response * scale / (thickness * 1e-10),
            )
    else:
        data.update(volume_a3=size, cumulative_kappa_w_m_k=response * scale)
    return data
