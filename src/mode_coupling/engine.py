"""Frozen two-mode energies, force projections and independent distortion residuals."""

from itertools import product

import numpy as np

from canvas import Structure
from canvas.core.geometry import minimum_image
from canvas.io.config_paths import check_output_path, overwrite_enabled
from canvas.io.json_files import atomic_write, read_json, digest_file
from .schema import resolve_mode_coupling_params


def _basis(ref, data):
    if list(ref.elements) != data["elements"] or not all(ref.pbc):
        raise ValueError("Supply the same ordered atoms in a fully periodic cell.")
    m = np.asarray(data["supercell_matrix"], float)
    if (m.shape != (3, 3) or not np.array_equal(m, m.round())
            or abs(np.linalg.det(m)) < .5 or len(data["modes"]) != 2):
        raise ValueError("Require an integer common cell and two real modes.")
    for row in data["modes"]:
        q = np.asarray(row["q_frac"], float)
        if (q.shape != (3,) or not np.isfinite(q).all()
                or not np.allclose(m @ q, (m @ q).round(), atol=1e-9, rtol=0)
                or not row["irrep"] or not row["phase"]):
            raise ValueError("Record an irrep, phase and commensurate primitive q.")
    basis = np.asarray([row["eigenvector"] for row in data["modes"]], float)
    masses = np.asarray(ref.masses, float)
    if (basis.shape != (2, len(masses), 3) or np.any(masses <= 0)
            or not np.allclose(np.einsum("aij,bij->ab", basis, basis),
                               np.eye(2), atol=1e-7, rtol=0)
            or not np.allclose(np.einsum("aij,i->aj", basis, np.sqrt(masses)),
                               0., atol=1e-7, rtol=0)):
        raise ValueError("Use two orthonormal mass-weighted modes without translations.")
    return basis / np.sqrt(masses[:, None])


def project_distortion(reference, distorted, data):
    """Remove affine deformation and translation, retaining the unprojected part."""
    u = _basis(reference, data)
    if (list(distorted.elements) != list(reference.elements)
            or not all(distorted.pbc)):
        raise ValueError("Provide a mapped fully periodic distortion in reference order.")
    ft = np.linalg.solve(reference.lattice, distorted.lattice)
    if np.linalg.det(ft) <= 0:
        raise ValueError("Inconsistent cell orientation.")
    delta = minimum_image((distorted.frac_coords - reference.frac_coords)
                          @ reference.lattice, reference.lattice)
    mass = np.asarray(reference.masses)
    shift = np.average(delta, weights=mass, axis=0)
    delta -= shift
    q = np.einsum("n,nj,inj->i", mass, delta, u)
    residual = delta - np.einsum("i,inj->nj", q, u)
    return dict(amplitudes=q.tolist(), translation_a=shift.tolist(),
                green_strain=((ft @ ft.T - np.eye(3))/2).tolist(),
                residual_a=residual.tolist(), internal_a=delta.tolist(),
                residual_mass_norm=float(np.sqrt((mass[:, None]*residual**2).sum())))


def _fit(grid, energies, forces):
    # Withhold all sign partners of the largest joint displacement.
    x, y = grid.T
    use = (abs(x) < x.max()) | (abs(y) < y.max())
    design = np.column_stack((x*x, x**4, y*y, y**4, x*x*y*y))
    c, _, rank, _ = np.linalg.lstsq(design[use], energies[use], rcond=None)
    if rank != 5:
        raise ValueError("Grid cannot distinguish the allowed quartic terms.")
    predicted = -np.column_stack((2*x*(c[0] + 2*c[1]*x*x + c[4]*y*y),
                                  2*y*(c[2] + 2*c[3]*y*y + c[4]*x*x)))
    surface = energies.reshape((len(np.unique(x)), -1))
    return dict(coefficients=dict(zip(("a1", "b1", "a2", "b2", "c12"), c.tolist())),
                held_out=(~use).tolist(),
                held_energy_error_ev=(design @ c - energies)[~use].tolist(),
                held_generalized_force_error=(predicted - forces)[~use].tolist(),
                sign_reversal_max_ev=max(float(abs(surface - arr).max())
                                         for arr in (surface[::-1], surface[:, ::-1])))


def run_mode_coupling(struct, potential, params=None):
    """Scan a frozen grid. Only fit declared independent sign symmetries."""
    p = resolve_mode_coupling_params(params)
    path = check_output_path(str(p.get("output_prefix", "canvas"))+"_mode_coupling.json",
                             [p.get("input_structure"), p["modes_file"], p["distorted_structure"]])
    if path.exists() and not overwrite_enabled(p):
        raise FileExistsError(path)
    data = read_json(p["modes_file"])
    u = _basis(struct, data)
    if not np.all(struct.selective_mask):
        raise ValueError("The frozen scan requires an unconstrained parent.")
    grid = np.array(list(product(p["mode_amplitudes"], repeat=2)), float)
    center = len(grid)//2
    result = dict(modes=data, modes_sha256=digest_file(p["modes_file"]),
                  amplitudes=grid.tolist(), boundary="frozen", scans=[])
    projection = None
    if p["distorted_structure"]:
        target = Structure.from_file(str(p["distorted_structure"]), backend=None)
        projection = project_distortion(struct, target, data)
        result["distortion"] = projection

    def evaluate(parent, shift):
        image = parent.copy()
        image.cartesian_coords = parent.cartesian_coords + shift
        energy, force, _ = potential.compute(image, True, False)
        if not np.isfinite(energy) or not np.isfinite(force).all():
            raise ValueError("Non-finite frozen-mode energy or force.")
        return float(energy), np.einsum("inj,nj->i", u, force)

    for strain in data.get("strains", [np.zeros((3, 3))]):
        strain = np.asarray(strain, float)
        if (strain.shape != (3, 3) or not np.allclose(strain, strain.T)
                or np.linalg.eigvalsh(strain).min() <= -1):
            raise ValueError("Supply symmetric small Cartesian strain matrices.")
        cell = struct.copy()
        cell.lattice = struct.lattice @ (np.eye(3) + strain)
        cell.frac_coords = struct.frac_coords.copy()
        observations = [evaluate(cell, q[0]*u[0] + q[1]*u[1]) for q in grid]
        energy, generalized = map(np.array, zip(*observations))
        relative = energy - energy[center]
        scan = dict(strain=strain.tolist(), reference_ev=float(energy[center]),
                    energy_change_ev=relative.tolist(), generalized_force=generalized.tolist())
        if data.get("independent_sign_symmetry") is True:
            scan.update(_fit(grid, relative, generalized))
        if projection is not None and not strain.any():
            q = projection["amplitudes"]
            a, b = u * np.array(q)[:, None, None]
            e1, e2, pair, full = [evaluate(cell, shift)[0] - energy[center]
                                  for shift in (a, b, a+b, np.array(projection["internal_a"]))]
            scan["distortion_change_ev"] = dict(single=[e1, e2], pair=pair, full=full,
                                                 coupling=pair-e1-e2, residual=full-pair)
        result["scans"].append(scan)
    if not result["scans"]:
        raise ValueError("Supply at least one frozen strain condition.")
    from canvas.io.plot_runtime import automatic_plot

    atomic_write(path, result)
    if automatic_plot(p):
        from .plotter import plot_mode_coupling

        plot_mode_coupling(result, **p)
    return result


def strain_coupling(scans):
    """Estimate strain derivatives of sign-even mode coefficients at zero strain.

    Require identical mode definitions and a unique symmetric pair for each step.
    The strain amplitude is the Frobenius norm of the small Cartesian strain,
    so a pure shear uses both off-diagonal entries. Coefficients retain their
    units per dimensionless amplitude. Report curvature from the center scan.
    """
    strains = np.asarray([s["strain"] for s in scans], float)
    names = ("a1", "b1", "a2", "b2", "c12")
    coeff = np.asarray([[s["coefficients"][k] for k in names] for s in scans])
    if (strains.shape != (len(scans), 3, 3) or len(scans) < 3
            or not np.isfinite(strains).all() or not np.isfinite(coeff).all()
            or not np.allclose(strains, strains.swapaxes(1, 2), atol=1e-12, rtol=0)):
        raise ValueError("Supply finite symmetric strains and fitted coefficients.")
    centers = np.flatnonzero(~strains.any(axis=(1, 2)))
    if centers.size != 1:
        raise ValueError("Require one reference at zero strain.")
    rows = []
    for i, strain in enumerate(strains):
        if not strain.any():
            continue
        h = np.linalg.norm(strain)
        if h < 1e-10:
            raise ValueError("The trial strain is too close to zero.")
        pairs = np.flatnonzero(np.linalg.norm(strains + strain, axis=(1, 2)) < 1e-12)
        if len(pairs) != 1:
            raise ValueError("Supply a unique opposite strain for every step.")
        if strain.flat[np.argmax(abs(strain))] < 0:
            continue
        j = int(pairs[0])
        slope = (coeff[i] - coeff[j])/(2*h)
        bend = (coeff[i] + coeff[j] - 2*coeff[centers[0]])/(h*h)
        rows.append(dict(positive=i, negative=j, direction=strain/h, step=h,
                         slope=dict(zip(names, slope)), curvature=dict(zip(names, bend))))
    return rows
