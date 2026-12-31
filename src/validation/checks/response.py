"""Observable checks for response. Inputs and outputs are JSON data."""

from itertools import product

import numpy as np
from numpy import asarray as arr
from scipy.constants import epsilon_0
from scipy.integrate import trapezoid
from scipy.linalg import sqrtm
from scipy.spatial.transform import Rotation

from .common import complex_data, derivative, strain_map
from .registry import identity, reduction


@reduction(
    "acoustic_tcv", "1/K", "Local quadratic interpolant derivative divided by speed"
)
def acoustic_tcv(p, r):
    t, v = map(arr, (p["temperature_k"], p["speed_m_s"]))
    return r, derivative(t, v) / v


@reduction(
    "fixed_e_speed_m_s", "m/s", "Square roots of eigenvalues of B(n)ᵀ C B(n) / density"
)
def acoustic_waves(p, r):
    d = p["data"]
    out = []
    for cut in d["cuts"]:
        b = strain_map(cut["direction"])
        out.append(
            np.sqrt(
                np.linalg.eigvalsh(b.T @ arr(d["stiffness_gpa"]) @ b)
                * 1e9
                / d["density_kg_m3"]
            )
        )
    return [sorted(x["fixed_e_speed_m_s"]) for x in r["cuts"]], out


@reduction(
    "speeds_m_s", "m/s", "Material acoustic tensor including the pre-stress term"
)
def acoustoelastic(p, r):
    e = arr(p["eta"])
    c = arr(p["c2_gpa"])
    x, y, z, a, b, d = e
    f = sqrtm([[1 + 2 * x, d, b], [d, 1 + 2 * y, a], [b, a, 1 + 2 * z]])
    m = f @ (arr(p["direction"]) / np.linalg.norm(p["direction"]))
    g = strain_map(m, normalize=False)
    h = np.einsum("ijk,k->ij", p["c3_gpa"], e)
    s = (c + h / 2) @ e
    q = f @ g.T @ (c + h) @ g @ f + np.eye(3) * (s @ g @ m)
    return r["speeds_m_s"], np.sqrt(np.linalg.eigvalsh(q) * 1e9 / p["density_kg_m3"])


@identity(
    "conductivity_w_mk",
    "W/(m K)",
    "Sum of mode heat capacities times diffusivities per volume",
)
def allen_feldman(p, r):
    return r["conductivity_w_mk"], np.tensordot(
        p["heat_j_k"], r["diffusivity_m2_s"], axes=1
    ) / (p["volume_a3"] * 1e-30)


@identity("volume_a3", "angstrom^3", "Basal area times axial repeat")
def biaxial_expansion(p, r):
    factor = np.sin(np.pi / 3) if p["symmetry"] == "hexagonal" else 1.0
    return r["volume_a3"], factor * arr(r["a_a"]) ** 2 * arr(r["c_a"])


@identity(
    "layer_trace", "modes", "Sum of layer projector traces equals degenerate rank"
)
def boundary_projection(p, r):
    groups = [g for line in r["groups"] for g in line]
    return [sum(g["trace"]) for g in groups], [len(g["bands"]) for g in groups]


@identity(
    "lowest_ev_a2",
    "eV/angstrom^2",
    "Lowest symmetric Hessian eigenvalue at each temperature",
)
def centroid_stability(p, r):
    return r["lowest_ev_a2"], np.linalg.eigvalsh(r["hessian_ev_a2"])[:, 0]


@reduction(
    "weight_trace",
    "modes",
    "Sum unfolded band weights per configuration and wave vector",
)
def configuration_spectrum(p, r):
    return r["weight_trace"], [arr(x["weights"]).sum(-1) for x in p["members"]]


@reduction(
    "coefficient",
    lambda p: "C" if p["dimension"] == 2 else "C/m",
    "Antisymmetric polarization response after homogeneous subtraction",
)
def curvature_response(p, r):
    diff = np.diff(arr(p["polarization"]) - p["homogeneous"], axis=1)[:, 0]
    return r["coefficient"], diff / (2 * arr(p["curvature_per_m"])[:, None])


@identity(
    "reconstructed_ionic", "relative", "Ionic tensor minus reconstruction residual"
)
def dielectric_partition(p, r):
    return r["reconstructed_ionic"], arr(r["ionic"]) - r["residual"]


@identity(
    "dielectric_total", "relative", "Complex electronic baseline plus ionic response"
)
def dielectric_spectrum(p, r):
    return [r["total"]["real"], r["total"]["imag"]], [
        arr(r["ionic"]["real"]) + r["electronic"],
        r["ionic"]["imag"],
    ]


@reduction("q_m4_c2", "m^4/C^2", "Quadratic design pseudoinverse in engineering order")
def electrostriction(p, r):
    x, y, z = arr(p["p_c_m2"]).T
    return r["q_m4_c2"], arr(p["relaxed_strain"]).T @ np.linalg.pinv(
        [x * x, y * y, z * z, y * z, x * z, x * y]
    )


@identity(
    "collision_ps_inv",
    "ps^-1",
    "Detailed balance in the symmetrized scattering operator",
)
def event_transport(p, r):
    return r["collision_ps_inv"], arr(r["collision_ps_inv"]).T


@identity(
    "held_max_ev_a",
    "eV/angstrom",
    "Differentiate quartic directional energy on held-out frames",
)
def fit_cell_quartic(p, r):
    b = arr(p["directions"]).reshape(len(p["directions"]), -1)
    u = arr(p["displacement_a"]).reshape(len(p["held_out"]), -1)
    f = -((u @ b.T) ** 3 * r["coefficients_ev_a4"]) @ b / 6
    return r["held_max_ev_a"], abs(
        (f - arr(p["residual_force_ev_a"]).reshape(f.shape))[p["held_out"]]
    ).max()


@identity(
    "residual_j_m3",
    "J/m^3",
    "Rebuild six cubic invariants including the temperature correction",
)
def fit_cubic_landau(p, r):
    u = arr(p["p_c_m2"]) ** 2
    x, y, z = u.T
    terms = np.column_stack(
        [
            u.sum(1),
            (u * u).sum(1),
            x * y + y * z + z * x,
            (u**3).sum(1),
            x * y * (x + y) + x * z * (x + z) + y * z * (y + z),
            x * y * z,
        ]
    )
    c = arr(r["coefficients"])
    if p.get("temperature_k") is not None:
        c = c + np.outer(arr(p["temperature_k"]) - r["origin_k"], r["slope"])
    return r["residual_j_m3"], (terms * c).sum(1) - p["delta_f_j_m3"]


@reduction(
    "mu_c_m", "C/m", "Pseudoinverse fit after subtracting uniform and surface responses"
)
def flexoelectric_tensor(p, r):
    x = arr(p["gradient_per_m"]).reshape(len(p["gradient_per_m"]), -1)
    y = arr(p["polarization"]) - p["homogeneous"] - p["surface"]
    sel = ~arr(p["held_out"]) if p.get("held_out") is not None else slice(None)
    return r["mu_c_m"], (np.linalg.pinv(x[sel]) @ y[sel]).T.reshape(3, 6, 3)


@reduction("sampled_gap_thz", "THz", "Adjacent sampled band spacing")
def gap_candidates(p, r):
    return r["sampled_gap_thz"], np.diff(p["frequency_thz"], axis=-1)[
        ..., p["lower_band"]
    ]


@identity("total", "C/m^2", "Clamped and ionic tensor sum")
def internal_partition(p, r):
    return r["total"], arr(r["clamped"]) + r["ionic"]


@reduction(
    "substrate_speed_m_s", "m/s", "Transverse wave speed from shear modulus and density"
)
def layered_sh(p, r):
    return r["substrate_speed_m_s"], np.sqrt(
        1e9 * p["substrate"]["shear_gpa"] / p["substrate"]["density_kg_m3"]
    )


@identity(
    "gap_thz", "THz", "Independently Fourier transform the blocks at reported nodes"
)
def locate_nodes(p, r):
    def gap(q):
        mat = sum(
            np.exp(2j * np.pi * np.dot(q, t)) * arr(b)
            for b, t in zip(p["blocks_thz2"], p["translations"])
        )
        w = np.linalg.eigvalsh(mat)
        return np.diff(np.sign(w) * np.sqrt(abs(w)))[p["band"]]

    return [x["gap_thz"] for x in r["candidates"]], [
        gap(x["q_frac"]) for x in r["candidates"]
    ]


@reduction(
    "delta_s", "J/(kg K)", "Integrate the Maxwell derivative along the applied load"
)
def mechanical_caloric(p, r):
    der = np.gradient(arr(p["loading"]), p["temperature_k"], axis=1, edge_order=2)
    return r["delta_s"], (-1 if p["control"] == "pressure" else 1) * trapezoid(
        der, p["load_pa"], axis=0
    )


@identity(
    "alpha_v_per_k", "1/K", "Sum mode contributions over wave vectors and branches"
)
def modal_expansion(p, r):
    return r["alpha_v_per_k"], arr(r["mode_per_k"]).sum(axis=(1, 2))


@reduction("lowest", "matrix unit", "Smallest Hermitian eigenvalue in each frame")
def mode_continuity(p, r):
    return r["lowest"], np.linalg.eigvalsh(p["matrices"])[:, 0]


@reduction(
    "permittivity_relative", "1", "Linear block of full quadratic fit in scaled fields"
)
def nonlinear_dielectric(p, r):
    e = arr(p["field_v_m"])
    scale = np.max(abs(e))
    x = e / scale
    q = arr([np.outer(v, v)[np.triu_indices(3)] for v in x])
    fit = (
        np.linalg.pinv(np.column_stack([np.ones(len(x)), x, q]))
        @ p["polarization_c_m2"]
    )
    return r["permittivity_relative"], np.eye(3) + fit[1:4].T / (scale * epsilon_0)


@reduction(
    "cage_rotation_matrix",
    "1",
    "Orthogonal alignment of paired ligand axes, independent of rotation vector branch",
)
def octahedral_order(p, r):
    b = arr(p["bonds_a"])
    axes = b[..., ::2, :] - b[..., 1::2, :]
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    expected = [
        Rotation.align_vectors(a, np.eye(3))[0].as_matrix()
        for a in axes.reshape(-1, 3, 3)
    ]
    return Rotation.from_rotvec(
        arr(r["rotation_rad"]).reshape(-1, 3)
    ).as_matrix(), expected


@reduction(
    "d_epsilon",
    lambda p: "m/V" if p["control"] == "field_v_m" else "dimensionless",
    "Centered complex dielectric difference",
)
def optical_derivative(p, r):
    d = (complex_data(p["plus"]) - complex_data(p["minus"])) / (2 * arr(p["step"]))
    return [r["d_epsilon"]["real"], r["d_epsilon"]["imag"]], [d.real, d.imag]


@reduction(
    "signed_modes",
    "THz",
    "Signed optical series preserves unstable modes in input order",
)
def optical_series(p, r):
    return [x["gamma_thz"] for x in r["samples"]], [
        x["gamma_thz"] for x in p["records"]
    ]


@identity(
    "difference_pm_v",
    "pm/V",
    "Converse pm/V minus direct pC/N in equivalent SI units",
)
def paired_field_response(p, r):
    return [x["difference_pm_v"] for x in r["field_scans"]], [
        arr(x["converse_pm_v"]) - x["direct_pc_n"] for x in r["field_scans"]
    ]


@reduction("reflectance_s", "1", "Fresnel s-polarized intensity for isotropic media")
def planar_optics(p, r):
    eps = complex_data(p["spectrum"]["total"])
    if not np.array_equal(eps, eps[:, 0, 0, None, None] * np.eye(3)):
        raise ValueError("Isotropic spectra required")
    theta = np.deg2rad(p["angle_deg"])
    u = np.sqrt(p["exterior_relative"]) * np.cos(theta)
    v = np.sqrt(eps[:, 0, 0] - p["exterior_relative"] * np.sin(theta) ** 2 + 0j)
    return r["reflectance_s"], abs((u - v) / (u + v)) ** 2


@reduction("mean_c_m2", "C/m^2", "Real-space average of local vector polarizations")
def polar_order(p, r):
    return r["mean_c_m2"], arr(p["polarization_c_m2"]).reshape(-1, 3).mean(0)


@reduction(
    "eigenvalues_gpa", "GPa", "Pressure-corrected stiffness in orthonormal Kelvin basis"
)
def pressure_stability(p, r):
    u = arr([1, 1, 1, 0, 0, 0])
    d = np.diag(np.sqrt(2 - u))
    b = d @ arr(p["stiffness_gpa"]) @ d + p["pressure_gpa"] * (
        np.outer(u, u) - 2 * np.eye(6)
    )
    return r["eigenvalues_gpa"], np.linalg.eigvalsh(b)


@reduction(
    "primary", "C/(m^2 K)", "Local derivative of clamped polarization within each phase"
)
def pyroelectric(p, r):
    rows = [x for x in r if x["status"] == "single_phase"]

    def deriv(ids):
        return derivative(arr(p["temperatures_k"])[ids], arr(p["clamped_p"])[ids])

    return np.vstack([x["primary"] for x in rows]), np.vstack(
        [deriv(x["indices"]) for x in rows]
    )


@reduction(
    "permittivity_relative",
    "1",
    "Rotate the Cartesian dielectric tensor on both indices",
)
def rotated_response(p, r):
    a = arr(p["rotation"])
    return r["permittivity_relative"], a @ p["permittivity_relative"] @ a.T


@identity(
    "residual_c_m2",
    "C/m^2",
    "Rebuild linear and quadratic polarization in each strain window",
)
def second_order(p, r):
    out = []
    for x in r:
        keep = np.max(abs(arr(p["strain"])), axis=1) <= x["cutoff"]
        a = arr(p["strain"])[keep]
        out.append(
            a @ arr(x["first_c_m2"]).T
            + 0.5 * np.einsum("ij,kjl,il->ik", a, x["second_c_m2"], a)
            - arr(p["delta_p_c_m2"])[keep]
        )
    return np.vstack([x["residual_c_m2"] for x in r]), np.vstack(out)


@reduction(
    "standard_error", "THz", "Independent-seed standard error of minimum signed mode"
)
def seed_intervals(p, r):
    values = [min(x["freqs_sscha_thz"][3:]) for x in p["records"] if x["converged"]]
    return r["intervals"]["soft_thz"]["standard_error"], np.std(
        values, ddof=1
    ) / np.sqrt(len(values))


@identity("stack_inverse_m2_f", "m^2/F", "Inverse areal capacitances in series")
def series_capacitance(p, r):
    return r["stack_inverse_m2_f"], arr(r["film_inverse_m2_f"]) + 1 / p[
        "electrode_capacitance_f_m2"
    ]


@identity(
    "alpha_area_per_k", "1/K", "Local quadratic area derivative divided by fitted area"
)
def sheet_expansion(p, r):
    a = arr(r["area_a2"])
    return r["alpha_area_per_k"], derivative(arr(p["temperature_k"]), a) / a


@reduction(
    "mean_pc_m",
    "pC/m",
    "Mean of bilinear samples at the supplied periodic stacking shifts",
)
def stacking_texture(p, r):
    grid = arr(p["pz_pc_m"])
    xy = (arr(p["registry"]) % 1) * grid.shape
    base = np.floor(xy).astype(int)
    w = xy - base
    values = 0.0
    for i, j in product(range(2), repeat=2):
        idx = (base + [i, j]) % grid.shape
        weight = np.where([i, j], w, 1 - w).prod(-1)
        values += grid[idx[..., 0], idx[..., 1]] * weight
    return r["mean_pc_m"], np.mean(values)


@identity(
    "strain_slopes",
    "coefficient per strain",
    "Opposite strain coefficient difference divided by twice the step",
)
def strain_coupling(p, r):
    pairs = [(x, k) for x in r for k in sorted(x["slope"])]

    def value(i, k):
        return p["scans"][i]["coefficients"][k]

    return [x["slope"][k] for x, k in pairs], [
        (value(x["positive"], k) - value(x["negative"], k)) / (2 * x["step"])
        for x, k in pairs
    ]


@reduction(
    "minimum_gap_thz", "THz", "Minimum distance to the complementary set of branches"
)
def subspace_topology(p, r):
    omega = arr(p["frequency_thz"])
    outer = np.delete(omega, p["bands"], axis=-1)
    return r["minimum_gap_thz"], np.min(
        abs(omega[..., p["bands"], None] - outer[..., None, :])
    )


@identity("excess_per_thz2", "THz^-2", "Surface spectral density minus bulk density")
def surface_spectrum(p, r):
    return r["excess_per_thz2"], arr(r["surface_per_thz2"]) - r["bulk_per_thz2"]


@identity("hill_gpa", "GPa", "Midpoint of Voigt and Reuss tensors")
def texture_average(p, r):
    return r["hill_gpa"], (arr(r["voigt_gpa"]) + r["reuss_gpa"]) / 2


@identity("net_charge", "1", "Sum signed texture charges across plaquettes")
def texture_charges(p, r):
    return r["net_charge"], np.sum(r["charge"])


@identity(
    "spectral_weight",
    "1",
    "Thermal line intensities plus omitted and nonpositive probability",
)
def thermal_emission(p, r):
    return sum(r["weights"]) + r["omitted_tail"] + r["nonpositive_weight"], 1


@identity(
    "unwrapped_c_m2",
    "C/m^2",
    "Raw polarization plus integer branch shifts in each cell",
)
def unwrap_berry_path(p, r):
    return r["unwrapped_c_m2"], arr(p["polarization_c_m2"]) + np.einsum(
        "ti,tij->tj", r["added_quanta"], r["quantum_c_m2"]
    )


@identity(
    "debye_waller", "1", "Zero-phonon fraction from sum of mode Huang-Rhys factors"
)
def vibronic_emission(p, r):
    return r["debye_waller"], np.exp(-sum(r["mode_huang_rhys"]))


@identity("gradient_j_m2", "J/m^2", "Wall gradient penalty times profile integral")
def wall_gradient(p, r):
    return [x["gradient_j_m2"] for x in r["rows"]], [
        x["gradient_factor"] * r["gradient_coefficient_j_m3_c_minus2"]
        for x in r["rows"]
    ]


@identity("total_w_mk", "W/(m K)", "Population and coherence tensor sum")
def wigner_conductivity(p, r):
    return r["total_w_mk"], arr(r["coherence_w_mk"]) + r["particle_w_mk"]
