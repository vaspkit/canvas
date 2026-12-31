"""Central derivatives of polarization, internal displacements and stress."""

import numpy as np

from canvas.polarization.normalization import SI_FACTORS

from .tensors import LABELS, reconstruct


def charge_response(charges, displacement, dimension, measure):
    """Contract unprojected Z*[ion,P,x] with nonaffine displacements in Å."""
    return (
        SI_FACTORS[dimension] / measure * np.einsum("aij,aj->i", charges, displacement)
    )


def derivatives(rows, ids, selected, ops, p, amplitude, dim, measure, charges):
    """Keep signed measured columns before any crystallographic projection."""
    lookup = {(row["direction"], row["strain"]): row for row in rows[1:]}
    if len(lookup) != len(rows) - 1:
        raise ValueError("Duplicate strain point")
    pairs = []
    for col in selected:
        name = LABELS[ids[col]]
        if any((name, h) not in lookup for h in (-amplitude, amplitude)):
            raise ValueError(f"Missing signed strain pair along {name}")
        pairs.append((lookup[name, -amplitude], lookup[name, amplitude]))
    raw = {}

    def derivative(mode, key):
        return np.array(
            [
                (np.asarray(b[mode][key]) - a[mode][key]) / (2 * amplitude)
                for a, b in pairs
            ]
        ).T

    for mode in ("clamped", "relaxed"):
        if p["calculate_" + mode]:
            for kind in ("proper", "improper"):
                raw[f"e_{mode}_{kind}"] = derivative(mode, kind)
    if p["calculate_clamped"] and p["calculate_relaxed"]:
        for kind in ("proper", "improper"):
            raw[f"e_ion_{kind}"] = raw[f"e_relaxed_{kind}"] - raw[f"e_clamped_{kind}"]
    if charges is not None and p["calculate_relaxed"]:
        raw["e_born"] = np.array(
            [
                charge_response(
                    charges,
                    np.asarray(b["relaxed"]["internal_a"]) - a["relaxed"]["internal_a"],
                    dim,
                    measure,
                )
                / (2 * amplitude)
                for a, b in pairs
            ]
        ).T
    if p["calculate_elastic"]:
        raw["c"] = derivative(
            "relaxed" if p["calculate_relaxed"] else "clamped", "stress"
        )
    return _project(raw, selected, ops, p, amplitude)


def automatic(ref, potential, ids, selected, ops, p, charges, dim, measure):
    """Differentiate the same proper and spatial polarizations as sample()."""
    from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
    from canvas.potentials.derivatives import strain_response

    response = strain_response(
        potential, ref, relaxed=p["calculate_relaxed"], force_tol=p["force_tol"],
        electric=True, stress=True,
    )
    cols = [ids[j] for j in selected]
    raw = {}
    for kind in ("proper", "improper"):
        clamped = response[kind][:, cols]
        ionic = response["ionic"][:, cols]
        if p["calculate_clamped"]:
            raw["e_clamped_" + kind] = clamped
            if p["calculate_relaxed"]:
                raw["e_ion_" + kind] = ionic
        if p["calculate_relaxed"]:
            raw["e_relaxed_" + kind] = clamped + ionic
    du = response["du"][:, cols].reshape(ref.num_atoms, 3, len(cols))
    if charges is not None and p["calculate_relaxed"]:
        raw["e_born"] = SI_FACTORS[dim] / measure * np.einsum(
            "aij,ajk->ik", charges, du
        )
    if p["calculate_elastic"]:
        factor = EV_PER_ANGSTROM_CUBED_TO_GPA / ref.volume
        if dim == 2:
            factor *= ref.volume * 0.1 / measure
        raw["c"] = factor * response["stiffness"][np.ix_(ids, cols)]
    record = _project(raw, selected, ops, p, None)
    record["internal_derivative_a"] = du.tolist()
    return record


def _project(raw, selected, ops, p, amplitude):
    projected = {
        key: reconstruct(value, selected, ops, stress=key == "c")
        for key, value in raw.items()
    }
    tensors = projected if p["symmetry_reduce"] else raw
    return dict(
        step=amplitude,
        measured={k: a.tolist() for k, a in raw.items()},
        projected={k: a.tolist() for k, a in projected.items()},
        projection_norm={
            k: float(np.linalg.norm(projected[k][:, selected] - a))
            for k, a in raw.items()
        },
        tensors={k: a.tolist() for k, a in tensors.items()},
    )


def internal_partition(result, masses, mode_displacements, frequencies_thz):
    """Resolve measured bulk ionic response by site or Gamma subspace.

    Columns are the actual engineering strain samples. The input modes are
    real displacements U[s,a,i] with U M U.T = I in inverse sqrt(amu).
    """
    from canvas.phonon.mode_analysis import _groups

    z = np.asarray(result["born_e"], float)
    m = np.asarray(masses, float)
    u = np.asarray(mode_displacements, float)
    f = np.asarray(frequencies_thz, float)
    if (result["dimension"] != 3 or z.shape != (m.size, 3, 3)
            or u.shape != (3 * m.size, m.size, 3) or f.shape != (len(u),)
            or not np.isfinite(f).all() or not np.isfinite(z).all()
            or np.any(m <= 0) or not np.allclose(np.einsum("sai,a,tai->st", u, m, u),
                                                np.eye(len(u)), atol=1e-7, rtol=0)):
        raise ValueError("Expected complete mass-normalized bulk Gamma modes.")
    if result.get("autodiff"):
        h = None
        data = result["autodiff"]["measured"]
        du = np.asarray(result["autodiff"]["internal_derivative_a"])
    else:
        step = result["differences"][0]
        h = step["step"]
        data = step["measured"]
        rows = {(r["direction"], r["strain"]): r["relaxed"]["internal_a"]
                for r in result["samples"] if "relaxed" in r}
        du = np.stack([(np.asarray(rows[j, h]) - rows[j, -h]) / (2 * h)
                       for j in result["sampled"]], axis=-1)
    scale = SI_FACTORS[3] / result["reference_measure"]
    sites = scale * np.einsum("aij,ajk->aik", z, du)
    charge = np.einsum("aij,saj->si", z, u)
    amplitude = np.einsum("sai,a,aik->sk", u, m, du)
    modes = scale * charge[:, :, None] * amplitude[:, None, :]
    groups = [dict(modes=(ids + 1).tolist(), tensor=modes[ids].sum(axis=0).tolist())
              for ids in _groups(f, 1e-4)]
    ion = np.asarray(data["e_ion_proper"])
    total = np.asarray(data["e_relaxed_proper"])
    reconstructed = modes.sum(axis=0) + data["e_clamped_proper"]
    return dict(unit="C/m²", sampled=result["sampled"], step=h,
                internal_derivative_a=du.tolist(), born_e=z.tolist(),
                sites=sites.tolist(), mode_groups=groups, ionic=ion.tolist(),
                site_residual=(sites.sum(axis=0) - ion).tolist(),
                mode_residual=(modes.sum(axis=0) - ion).tolist(),
                clamped=data["e_clamped_proper"], total=total.tolist(),
                reconstructed=reconstructed.tolist(), residual=(reconstructed - total).tolist())


def second_order(strain, delta_p_c_m2, cutoffs, *, measure):
    """Fit linear and symmetric quadratic columns from paired full-rank strains."""
    x, y = np.asarray(strain,float), np.asarray(delta_p_c_m2,float)
    if (measure not in ("green", "infinitesimal") or x.ndim!=2 or x.shape[1]!=6
            or y.shape!=(len(x),3) or not np.isfinite(x).all() or not np.isfinite(y).all()
            or len(set(cutoffs))<2):
        raise ValueError("Supply matched 3D responses, strain convention and two windows.")
    i,j = np.triu_indices(6)
    rows = []
    for limit in sorted(set(cutoffs)):
        if not np.isfinite(limit) or limit<=0:
            raise ValueError("Supply positive strain limits.")
        keep = abs(x).max(axis=1)<=limit
        a = x[keep]/limit
        if any(not np.any(np.all(abs(a+point)<1e-10,axis=1)) for point in a):
            raise ValueError("Missing signed strain partner.")
        design = np.column_stack([a, a[:,i]*a[:,j]*np.where(i==j,.5,1.)])
        coeff, _, rank, sv = np.linalg.lstsq(design, y[keep],rcond=None)
        if rank<27:
            raise ValueError("Need mixed strains and all six directions in each window.")
        h = np.empty((3,6,6))
        h[:,i,j] = h[:,j,i] = coeff[6:].T/limit**2
        rows.append(dict(first_c_m2=coeff[:6].T/limit, second_c_m2=h,
                         residual_c_m2=design@coeff-y[keep], condition=sv[0]/sv[-1],
                         measure=measure, cutoff=limit))
    return rows



def paired_field_response(elements, samples, field_scans, epsilon_eta_f_m, symmetry_prec):
    """Recompute bulk, symmetry-reduced piezo scans from saved physical samples.

    No model is evaluated. Use the same signed engineering strains and zero-field
    reference for both derivatives. The 3×6 stress-charge tensor e is in C/m².
    Fixed-D stiffening is eᵀ ε⁻¹ e in Pa, with ε in F/m. Only the absolute field
    step in V/Å and six ordered field states enter the converse derivative.
    """
    from canvas.core.structure import Structure
    from .quality import branch_warnings, check_branch, symmetry_checks
    from .tensors import elastic, independent, inverse_root, operations

    if (len(field_scans) != 2 or not samples or samples[0]["direction"] != "reference"
            or samples[0]["strain"] != 0 or symmetry_prec <= 0):
        raise ValueError("Require a zero-strain reference and two field scans.")
    ref = samples[0]["reference"]
    cell = Structure(ref["lattice_a"], ref["positions_a"], elements,
                     coords_are_cartesian=True, backend="native")
    epsilon = np.asarray(epsilon_eta_f_m, float)
    if (epsilon.shape != (3, 3) or not np.isfinite(epsilon).all()
            or not np.allclose(epsilon, epsilon.T, atol=1e-20, rtol=1e-8)):
        raise ValueError("Supply a symmetric absolute permittivity in F/m.")
    inverse_root(epsilon)
    ids = list(range(6))
    ops = operations(cell, ids, symmetry_prec)
    selected = independent(ops)
    if len(samples) != 1 + 4*len(selected) or branch_warnings(samples):
        raise ValueError("Use two complete continuous signed strain scans.")
    for sample in samples[1:]:
        check_branch(ref, sample, 3, cell.volume)
    settings = dict(calculate_clamped=True, calculate_relaxed=True,
                    calculate_elastic=True, symmetry_reduce=True)
    steps, results = [], []
    last_h, last_s = 0., 0.
    for scan in sorted(field_scans, key=lambda x: x["strain_step"]):
        h, s = scan["strain_step"], scan["field_step_v_a"]
        fields = np.asarray([row["field0_v_a"] for row in scan["states"]])
        strain = np.asarray([row["strain"] for row in scan["states"]])
        born = np.asarray(scan["born_force_e"], float)
        required = np.repeat(np.eye(3), 2, axis=0)*np.tile([-s, s], 3)[:, None]
        if (not h > last_h or not s > last_s or fields.shape != (6, 3)
                or strain.shape != (6, 6) or born.shape != (len(cell), 3, 3)
                or not np.isfinite(strain).all() or not np.isfinite(born).all()
                or not np.allclose(fields, required, atol=0., rtol=1.e-12)):
            raise ValueError("Check paired x/y/z field states and Born charges.")
        last_h, last_s = h, s
        direct = derivatives(samples, ids, selected, ops, settings, h, 3,
                             cell.volume, born)
        steps.append(direct)
        data = direct["tensors"]
        e = np.asarray(data["e_relaxed_proper"])
        fit = elastic(np.asarray(data["c"]), e, 3)
        if fit["d_pc_n"] is None:
            raise ValueError("Unstable stiffness cannot yield a direct coefficient.")
        fixed_e = np.asarray(fit["stiffness"])
        # One Å/V equals 100 pm/V. Pair order is minus then plus.
        converse = 100.*(strain[1::2]-strain[::2])/(2*s)
        results.append(dict(
            strain_step=h, field_step_v_a=s, stiffness_fixed_e_gpa=fixed_e,
            stiffness_fixed_d_gpa=fixed_e+1.e-9*e.T@np.linalg.solve(epsilon, e),
            e_ion_force=data["e_born"], e_ion_polarization=data["e_ion_proper"],
            direct_pc_n=fit["d_pc_n"], converse_pm_v=converse,
            difference_pm_v=converse-fit["d_pc_n"],
        ))
    return dict(field_scans=results, voigt=LABELS,
                symmetry=symmetry_checks(ops, selected, LABELS, steps))
