"""Independent reductions of numerical inputs, without solver or file access."""

from math import fsum, log
from operator import itemgetter

import numpy as np
from scipy.constants import elementary_charge, electron_volt
from scipy.linalg import lstsq
from scipy.spatial.distance import pdist
from scipy.special import spherical_jn
from scipy.stats import linregress

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA, KB_EV_PER_KELVIN


def _diffraction(p):
    """Debye intensity in fm² from the spherical Bessel function j0(Qr)."""
    b = np.asarray(p["scattering_lengths_fm"], float)
    prob = p.get("occupancies")
    prob = np.ones_like(b) if prob is None else np.asarray(prob, float)
    i, j = np.triu_indices(len(b), 1)
    distances = pdist(p["cartesian_a"])
    pair = (prob * b)[i] * (prob * b)[j]
    diagonal = fsum(prob * b**2)
    return [diagonal + 2 * fsum(pair * spherical_jn(0, q * distances))
            for q in p["q_inv_a"]]


def _layers(p):
    """Resolve orthogonal rigid subspaces, then take traces per frequency group."""
    mass = np.asarray(p["masses"], float)
    labels = np.asarray(p["layer_ids"])
    axis = np.asarray(p["normal"], float)
    axis = axis / np.linalg.norm(axis)
    vectors = np.asarray(p["vectors"], complex).reshape(len(mass), 3, -1)
    # Project the mass-weighted columns onto each rigid layer and the whole
    # cell. Squared norm differences remove translations before averaging.
    rigid = np.zeros_like(vectors)
    for label in np.unique(labels):
        mask = labels == label
        u = np.sqrt(mass[mask] / mass[mask].sum())
        center = np.tensordot(u, vectors[mask], axes=1)
        rigid[mask] = u[:, None, None] * center
    u = np.sqrt(mass / mass.sum())
    translation = u[:, None, None] * np.tensordot(u, vectors, axes=1)
    relative = rigid - translation
    normal = np.einsum("i,j,ajk->aik", axis, axis, relative)
    parts = translation, normal, relative - normal, vectors - rigid
    weights = np.array([np.sum(abs(x)**2, axis=(0, 1)) for x in parts]).T
    freq = np.asarray(p["frequencies"], float)
    order = freq.argsort()
    breaks = np.flatnonzero(np.diff(freq[order]) > p.get("tolerance", 1e-5))
    for group in np.split(order, breaks + 1):
        weights[group] = weights[group].mean(axis=0)
    return weights


def _conductivity(p):
    """Accumulate [T,bin,3,3] directly, assigning ties to the upper bin."""
    from bisect import bisect_right

    modes = np.asarray(p["record"]["mode_kappa_tensors"], float)
    cuts = p["cuts_thz"]
    bands = np.zeros((len(modes), len(cuts) + 1, 3, 3))
    for q, row in enumerate(p["record"]["frequencies_thz"]):
        for band, frequency in enumerate(row):
            bands[:, bisect_right(cuts, frequency)] += modes[:, q, band]
    return bands


def _stiffness(p):
    """Isothermal stress derivatives in GPa from a pivoted QR fit.

    Fit [1, x_i, x_i x_j] with each engineering strain scaled by its
    largest magnitude. Double diagonal coefficients for the second
    derivative. One energy row per temperature, in eV per reference cell.
    """
    x = np.asarray(p["strains"], float)
    scale = np.max(abs(x), axis=0)
    z = x / scale
    energy = np.asarray(p["free_energy_ev"], float)
    pairs = [(i, j) for i in range(6) for j in range(i + 1)]
    terms = [z[:, i] * z[:, j] for i, j in pairs]
    design = np.column_stack([np.ones(len(x)), z, *terms])
    coeff, _, rank, _ = lstsq(
        design, (energy - energy.mean(axis=1, keepdims=True)).T,
        lapack_driver="gelsy",
    )
    if rank != design.shape[1]:
        raise ValueError("Rank-deficient thermoelastic reference fit")
    h = np.empty((len(energy), 6, 6))
    for (i, j), value in zip(pairs, coeff[7:]):
        h[:, i, j] = h[:, j, i] = value * (1 + (i == j)) / (scale[i] * scale[j])
    return h * (electron_volt * 1e21 / p["volume_a3"])


def _born(p):
    """Integrate each site's Cartesian Z* dr by midpoint interpolation.

    The path is piecewise linear in positions and charges. One electron
    charge per square angstrom is e * 1e20 C/m².
    """
    z = np.asarray(p["born_e"], float)
    total = np.zeros(3)
    values = []
    for step, dr in enumerate(np.diff(p["positions_a"], axis=0)):
        for atom, displacement in enumerate(dr):
            start = z[step, atom]
            mid = start + 0.5 * (z[step + 1, atom] - start)
            total += mid @ displacement
        values.append(total * (elementary_charge * 1e20 / p["volume_a3"]))
    return values


def _curvature(p):
    """Difference the slopes of the left and right segments, in eV/Å²."""
    left, center, right = np.moveaxis(np.asarray(p["free_energy_ev"], float), -1, 0)
    h = np.asarray(p["steps_a"], float)
    return ((right - center) / h - (center - left) / h) / h


def _relaxed(p):
    """Eliminate internal coordinates by solving K u = -G for all strains."""
    if p.get("force_constants") is None or p.get("coupling") is None:
        raise ValueError("Reconstruction needs force_constants and coupling")
    g = np.asarray(p["coupling"], float)
    return p["clamped"] - g.T @ np.linalg.solve(p["force_constants"], g)


def _bending(p):
    """Fit all signed curvatures at once, with the flat energy held fixed."""
    k = np.asarray(p["curvatures"], float)
    energy = np.subtract(p["energies_ev"], p["membrane_ev"], dtype=float)
    design = 0.5 * p["area_a2"] * k[:, None]**2
    return np.linalg.lstsq(design, energy - energy[k == 0], rcond=None)[0][0]


def _activation(p):
    """Use the same CANVAS conversion for the eV/GPa pressure slope."""
    slope = linregress(p["pressure_gpa"], p["barrier_ev"]).slope
    return slope * EV_PER_ANGSTROM_CUBED_TO_GPA


def _exit(p):
    """Use the embedded jump chain instead of continuous residence times."""
    rates = np.asarray(p["internal_s"], float)
    exits = np.asarray(p["exits_s"], float)
    total = rates.sum(axis=1) + exits.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("Every basin state needs an outgoing jump")
    # Expected visits v satisfy v = e_entry + P_internal.T @ v.
    system = np.eye(len(rates)) - (rates / total[:, None]).T
    visits = np.linalg.solve(system, np.eye(len(rates))[p["entry"]])
    return visits @ (exits / total[:, None])


def _arrhenius(p):
    """Weighted, centered regression of ln D vs 1/T in sorted phase order."""
    x = 1 / np.asarray(p["temperature_k"], float)
    y = np.log(p["diffusion_cm2_s"])
    labels = p.get("phases")
    labels = np.zeros(len(x)) if labels is None else np.asarray(labels)
    w = p.get("weights")
    weights = np.ones_like(x) if w is None else np.asarray(w, float)
    energies = []
    for label in np.unique(labels):
        mask = labels == label
        w = weights[mask]
        dx = x[mask] - np.average(x[mask], weights=w)
        dy = y[mask] - np.average(y[mask], weights=w)
        slope = fsum(w * dx * dy) / fsum(w * dx**2)
        energies.append(-8.617333262145e-5 * slope)
    return energies


def _phase_energies(result):
    fits = result.get("phase_fits", {"all": result})
    return [fits[key]["activation_energy_ev"] for key in sorted(fits)]


def _work(p):
    """Evaluate both exponential averages relative to their minimum work."""
    kt = KB_EV_PER_KELVIN * p["forward"][0]["temperature_k"]
    values = []
    for direction, sign in (("forward", 1), ("reverse", -1)):
        work = np.asarray([r["cumulative_work_ev"][-1] for r in p[direction]])
        low = work.min()
        mean = fsum(np.exp((low - work) / kt)) / len(work)
        values.append(sign * (low - kt * log(mean)))
    return values


# Observable, unit, independent method, formula, reference and result selector.
REFERENCES = {
    "debye_cluster": (
        "intensity_fm2", "fm^2", "pair distances and spherical Bessel j0",
        "I = sum(p b²) + 2 sum(i<j, p_i b_i p_j b_j j0(Qr_ij))",
        _diffraction, itemgetter("intensity_fm2")),
    "layer_modes": (
        "weights", "1", "orthogonal rigid-layer projectors",
        "trace(E* P E) / rank for translation, breathing, shear and internal",
        _layers, itemgetter("weights")),
    "conductivity_decomposition": (
        "bands", "W/(m K)", "mode-wise frequency binning",
        "K_bin = sum of signed-frequency modal tensors in [lo, hi)",
        _conductivity, itemgetter("bands")),
    "thermoelastic_tensor": (
        "isothermal_gpa", "GPa", "pivoted QR on strain monomials",
        "C_T = Hessian(F) / V in engineering Voigt order",
        _stiffness, itemgetter("isothermal_gpa")),
    "born_path_contributions": (
        "integrated.reconstructed_c_m2", "C/m^2", "site-wise midpoint quadrature",
        "Delta P = e / V sum(Z_mid* Delta r)",
        _born, lambda r: r["integrated"]["reconstructed_c_m2"]),
    "centroid_curvature": (
        "by_seed_ev_a2", "eV/angstrom^2", "adjacent secant slopes",
        "F'' = (slope_right - slope_left) / h",
        _curvature, itemgetter("by_seed_ev_a2")),
    "internal_relaxation": (
        "reconstructed", None, "direct Schur complement",
        "C_rel = C_fixed - G^T K^-1 G",
        _relaxed, itemgetter("reconstructed")),
    "bending_rigidity": (
        "rigidity_ev", "eV", "signed-curvature least squares",
        "Delta E - Delta E_membrane = D A k² / 2 (even component)",
        _bending, itemgetter("rigidity_ev")),
    "activation_volume": (
        "activation_volume_a3", "angstrom^3", "centered pressure regression",
        "V_act = d(barrier) / dP", _activation, itemgetter("activation_volume_a3")),
    "basin_escape": (
        "exit_probability", "1", "embedded Markov jump chain",
        "p = e_entry^T (I - P_internal)^-1 P_exit",
        _exit, itemgetter("exit_probability")),
    "compute_arrhenius_analysis": (
        "activation_energy_ev", "eV", "weighted centered regression",
        "Ea = -k_B d ln(D) / d(1/T), phases in sorted order",
        _arrhenius, _phase_energies),
    "switching_work": (
        "directional_jarzynski_ev", "eV", "minimum-shifted work average",
        "Delta F = -s k_B T ln mean(exp(-W/k_B T)), s = +1 forward, -1 reverse",
        _work, itemgetter("jarzynski_forward_ev", "jarzynski_reverse_ev")),
}
