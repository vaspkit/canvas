"""Zone-center electric modes at fixed strain, with a directional LO limit."""

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.phonon.classifier import PhononIrrepsClassifier
from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.solver import StrictPhononSolver


def gamma_response(struct, potential, nac, step, prefix, *,
                   derivative_method="finite_difference"):
    """Project analytic Gamma modes and evaluate the harmonic ionic response."""
    forces = potential.compute(struct, True, False)[1]
    fmax = float(np.linalg.norm(forces, axis=1).max())
    runner = DisplacementRunner(
        struct,
        potential,
        [1, 1, 1],
        disp_delta=step,
        asr_mode="reciprocal",
        checkpoint_file=f"{prefix}_gamma_checkpoint.json",
    )
    runner.derivative_method = derivative_method
    fc = runner.run()
    gamma = np.zeros(3)
    analytic = StrictPhononSolver(fc, quiet=True)
    frequency, vectors = analytic.solve_eigenvalues(gamma)
    basis = np.real_if_close(vectors)
    if np.iscomplexobj(basis):
        raise ValueError("Expected real eigenvectors at Gamma")
    masses = np.asarray(struct.masses)
    # Identify translations by overlap, never by their sorted branch numbers.
    t = np.kron(np.sqrt(masses[:, None] / masses.sum()), np.eye(3))
    translations = np.sum((t.T @ basis) ** 2, axis=0) > 1 - 1e-7
    if translations.sum() != 3:
        raise ValueError("Cannot isolate the three acoustic translations")
    disp = basis.T.reshape(-1, len(masses), 3) / np.sqrt(masses[None, :, None])
    charges = np.einsum("aij,saj->si", nac.born, disp)
    strengths = np.sum(charges**2, axis=1)
    labels = ["N/A"] * len(frequency)
    if not np.any(getattr(potential, "electric_field", 0)):
        classified = PhononIrrepsClassifier(struct).classify_modes(
            gamma, frequency, basis, degenerate_tol=1e-4
        )
        labels = [item["ir_label"] for item in classified]
    lo = StrictPhononSolver(fc, quiet=True, nac=nac)
    longitudinal, lo_basis = lo.solve_eigenvalues(gamma)
    # Eigenvectors may rotate within a degenerate subspace or mix under NAC.
    overlap = abs(basis.T @ lo_basis) ** 2
    optical = ~translations
    soft = optical & (frequency < -1e-4) & (strengths > 1e-10)
    result = dict(
        gamma_thz=frequency.tolist(),
        gamma_nac_thz=longitudinal.tolist(),
        direction_reciprocal=nac.gamma_direction.tolist(),
        nac_overlap_squared=overlap.tolist(),
        irrep=labels,
        translation=translations.tolist(),
        mode_charge_e_sqrt_amu=charges.tolist(),
        site_mode_charge_e_sqrt_amu=np.einsum("aij,saj->sai", nac.born, disp).tolist(),
        ir_strength_e2_amu=strengths.tolist(),
        soft_modes=(np.flatnonzero(soft) + 1).tolist(),
        displacement_a=step if derivative_method == "finite_difference" else None,
        derivative_method=derivative_method,
        fmax_ev_a=fmax,
        dielectric_clamped=nac.dielectric.tolist(),
    )
    if np.any(frequency[optical] <= 1e-4):
        result["static_status"] = "unstable_or_zero_optical_mode"
    elif fmax > 1e-3:
        result["static_status"] = "residual_forces_above_0.001_eV_per_A"
    else:
        # Frequency conversion yields force-constant eigenvalues in eV/(amu Å²).
        values = (frequency[optical] / EV_AMU_ANG2_TO_THZ) ** 2
        mode = np.zeros((len(frequency), 3, 3))
        z = charges[optical]
        mode[optical] = (
            (4 * np.pi * nac.factor / struct.volume)
            * z[:, :, None]
            * z[:, None, :]
            / values[:, None, None]
        )
        ion = mode.sum(axis=0)
        result.update(
            static_status="stable_at_gamma",
            mode_dielectric=mode.tolist(),
            dielectric_ionic=ion.tolist(),
            dielectric_static=(nac.dielectric + ion).tolist(),
        )
    return result, disp


def dielectric_partition(response, *, explicit_modes=None, sublattices=None):
    """Sum relative dielectric tensors in frequency groups and by site.

    The optional one-based explicit modes must be complete optical groups.
    Each pair's cross term is split equally between its two sites.
    """
    from canvas.phonon.mode_analysis import _groups

    if response["static_status"] != "stable_at_gamma":
        raise ValueError("Static partition requires stable optical modes at equilibrium.")
    f = np.asarray(response["gamma_thz"], float)
    optical = ~np.asarray(response["translation"], bool)
    mode = np.asarray(response["mode_dielectric"], float)
    ion = np.asarray(response["dielectric_ionic"], float)
    electronic = np.asarray(response["dielectric_clamped"], float)
    if (mode.shape != (len(f), 3, 3) or optical.shape != f.shape
            or not np.isfinite(mode).all() or not np.isfinite(f).all()
            or np.any(f[optical] <= 1e-4)):
        raise ValueError("Invalid static optical response.")
    explicit = set() if explicit_modes is None else set(explicit_modes)
    if (any(type(i) is not int for i in explicit)
            or not explicit.issubset(np.flatnonzero(optical) + 1)):
        raise ValueError("Explicit modes must use one-based optical indices.")
    groups = []
    for indices in _groups(f, 1e-4):
        if not optical[indices].any():
            continue
        ids = (indices + 1).tolist()
        selected = explicit.intersection(ids)
        if selected and len(selected) != len(indices):
            raise ValueError("Do not split a degenerate optical group.")
        groups.append(dict(modes=ids, tensor=mode[indices].sum(axis=0),
                           explicit=None if explicit_modes is None else bool(selected)))
    background = None
    if explicit_modes is not None:
        background = electronic + sum(g["tensor"] for g in groups if not g["explicit"])
    result = dict(groups=groups, electronic=electronic, ionic=ion,
                  reconstructed_ionic=mode.sum(axis=0), residual=mode.sum(axis=0) - ion,
                  background=background)
    if sublattices is not None:
        sites = np.asarray(response["site_mode_charge_e_sqrt_amu"], float)
        labels = np.asarray(sublattices)
        if (sites.shape != (len(f), len(labels), 3) or labels.ndim != 1
                or not np.isfinite(sites).all()):
            raise ValueError("Supply one sublattice identifier per charge site.")
        q = sites.sum(axis=1)
        if not np.allclose(q, response["mode_charge_e_sqrt_amu"], atol=1e-9):
            raise ValueError("Site charges do not reconstruct the mode charges.")
        norms = np.sum(q**2, axis=1)
        factor = np.divide(np.trace(mode, axis1=1, axis2=2), norms,
                           out=np.zeros_like(f), where=norms > 0)
        contributions = []
        names = np.unique(labels)
        for label in names:
            z = sites[:, labels == label].sum(axis=1)
            weighted = np.einsum("m,mi,mj->ij", factor, z, q)
            contributions.append((weighted + weighted.T) / 2)
        result.update(sublattices=names, sublattice_tensors=np.asarray(contributions),
                      sublattice_residual=sum(contributions) - ion)
    return result
