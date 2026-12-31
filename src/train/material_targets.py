"""Differentiable, explicitly matched MACE property targets on training frames."""

import numpy as np
import torch
from canvas.constants import EV_AMU_ANG2_TO_THZ, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.io.json_files import read_json
from canvas.potentials.mlip.graph import atomic_graph

from canvas.validation.materials import formation_reference, volume_grid, volume_samples

from .objectives import property_loss


def _phonon_stencil(cell, row, step):
    """Displace each home atom once per sign, then Fourier sum the response.

    Only q commensurate with the supercell is exact for folded force
    constants. The unitary basis phase of the primitive atoms cancels
    from the eigenvalues. No shortest-image interpolation is used.
    """
    from canvas.core.builder import StructureBuilder

    q = np.asarray(row["qpoints"], dtype=float)
    repeats = np.asarray(row["supercell"])
    if repeats.shape == (3,):
        repeats = np.diag(repeats)
    if (
        repeats.shape != (3, 3)
        or repeats.dtype.kind not in "iu"
        or q.ndim != 2
        or q.shape[1] != 3
        or not len(q)
        or not np.isfinite(q).all()
        or np.any(q[:, ~np.asarray(cell.pbc, bool)])
    ):
        raise ValueError(
            "Use integer supercell and fractional qpoints along periodic axes"
        )
    cycles = q @ repeats.T
    if not np.allclose(cycles, np.rint(cycles), atol=1e-10, rtol=0):
        raise ValueError("Training qpoints must be commensurate with the supercell")
    sc, indices, translations = StructureBuilder.make_supercell(cell, repeats)
    home = np.flatnonzero(np.all(translations == 0, axis=1))
    if not np.array_equal(indices[home], np.arange(len(cell))):
        raise ValueError("Missing or unordered primitive atom anchors")
    states = []
    for i in home:
        for axis in range(3):
            for sign in (-1, 1):
                sample = sc.copy()
                xyz = sc.cartesian_coords.copy()
                xyz[i, axis] += sign * step
                sample.cartesian_coords = xyz
                states.append(sample)
    phase = np.exp(2j * np.pi * q @ (translations @ np.linalg.inv(cell.lattice)).T)
    return states, (step, indices, phase, np.asarray(cell.masses))


def _dynamical(out, stencil):
    """D(q) in THz², shape (Q,3N,3N), with mass factors in amu."""
    h, indices, phase, masses = stencil
    n = 3 * len(masses)
    f = out["forces"].reshape(n, 2, len(indices), 3)
    fc = (f[:, 0] - f[:, 1]) / (2 * h)
    weights = torch.as_tensor(phase, device=fc.device)
    folded = fc.new_zeros((len(phase), n, n // 3, 3), dtype=weights.dtype)
    folded.index_add_(
        2, torch.as_tensor(indices, device=fc.device), weights[:, None, :, None] * fc
    )
    matrix = folded.reshape(-1, n, n)
    roots = fc.new_tensor(masses).repeat_interleave(3).sqrt()
    return (
        0.5
        * (matrix + matrix.mH)
        * EV_AMU_ANG2_TO_THZ**2
        / (roots[:, None] * roots[None, :])
    )


_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _stencil(row, frames):
    """Build the geometry stencil once, never reading validation/test labels."""

    def get(index):
        if type(index) is not int or not 0 <= index < len(frames):
            raise ValueError("Use zero-based training frame indices")
        return frames[index][0].copy()

    cell = get(row["frame"])
    kind = row["property"]
    label = row["label"]
    if kind in ("phase", "surface", "gsfe", "tensile"):
        from .curve_targets import coefficients

        states = [cell] + [get(i) for i in row["images"]]
        key, info = coefficients(kind, states, row)
        return states, key, label, info
    if kind == "elastic_reduced":
        from .curve_targets import reduced_stencil

        states, info = reduced_stencil(cell, row["step"])
        return states, f"elastic_{int(sum(cell.pbc))}d", label, info
    if kind == "eos":
        ratios, ref = volume_grid(row["volume_ratios"])
        return volume_samples(cell, ratios), kind, label, ref
    if kind == "defect":
        defect = get(row["defect_frame"])
        coeff = formation_reference(cell, defect, row.get("chemical_potentials", {}))
        return [cell, defect], kind, label, coeff
    if kind == "migration":
        images = [cell] + [get(i) for i in row["images"]]
        if len(images) < 3:
            raise ValueError("Supply interior and final training frames")
        from canvas.validation.propagation import _check_cell

        ids = cell.site_properties.get("id")
        if ids is not None and np.unique(ids).size != len(cell):
            raise ValueError("Duplicate atom IDs in migration path")
        for image in images[1:]:
            _check_cell(cell, image)
            if not np.array_equal(ids, image.site_properties.get("id")):
                raise ValueError("Inconsistent migration path atom IDs")
        return images, kind, label, None
    if kind == "barrier":
        saddle = get(row["saddle"])
        if (
            list(cell.elements) != list(saddle.elements)
            or tuple(cell.pbc) != tuple(saddle.pbc)
            or not np.allclose(cell.lattice, saddle.lattice, atol=1e-9, rtol=0)
        ):
            raise ValueError("Use matched fixed-cell initial and saddle structures")
        return [cell, saddle], "energy_difference", label, None
    h = row["step"]
    if type(h) not in (float, int) or not 0 < h < 1:
        raise ValueError("Invalid finite-difference step")
    if kind == "phonon":
        states, stencil = _phonon_stencil(cell, row, h)
        return states, "dynamical_matrix", label, stencil
    if kind == "elastic_tensor":
        if not all(cell.pbc):
            raise ValueError("Bulk stiffness requires three periodic axes")
        states = []
        for i, j in _VOIGT:
            for sign in (-1, 1):
                # Engineering shear gamma_ij = 2 epsilon_ij.
                transform = np.eye(3)
                transform[i, j] += sign * h / 2
                transform[j, i] += sign * h / 2
                sample = cell.copy()
                sample.lattice = cell.lattice @ transform
                sample.frac_coords = cell.frac_coords.copy()
                states.append(sample)
        return states, kind, label, h
    if kind == "elastic":
        axis = row["axis"]
        if type(axis) is not int or axis not in (0, 1, 2) or not all(cell.pbc):
            raise ValueError("Axial elastic curvature requires a 3D cell and axis")
        states = [cell.copy(), cell, cell.copy()]
        for sign, sample in zip((-1, 1), states[::2]):
            scale = np.eye(3)
            scale[axis, axis] += sign * h
            sample.lattice = cell.lattice @ scale
            sample.frac_coords = cell.frac_coords.copy()
        return states, "elastic", label, h
    if kind != "gamma":
        raise ValueError("Unknown material target")
    states = []
    for axis in range(3 * len(cell)):
        for sign in (-1, 1):
            sample = cell.copy()
            xyz = cell.cartesian_coords.copy()
            xyz[axis // 3, axis % 3] += sign * h
            sample.cartesian_coords = xyz
            states.append(sample)
    return states, "dynamical_matrix", label, h


def material_objective(model, head, frames, filename):
    """Add each scaled target once per training batch, never to validation.

    Barrier is E_saddle - E_initial in eV. Axial energy curvature at fixed
    internal coordinates is (E+ + E- - 2 E0)/(V h²) in eV/Å³ before conversion
    to GPa. Interpret it as C_iiii at zero prestress. The Gamma matrix uses
    H_ab = -dF_b/dx_a in eV/Å², divided by sqrt(m_a m_b) in amu and converted
    to squared THz. Its signed eigenvalues retain unstable modes.
    """
    return _material_terms(model, head, frames, read_json(filename))


def _material_terms(model, head, frames, rows):
    """Resolve frame indices only in the explicitly supplied split."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty property training records")
    jobs = [_stencil(row, frames) for row in rows]

    def evaluate(report=False, *, components=False):
        terms = []
        records = []
        for row, (cells, key, label, h) in zip(rows, jobs):
            force = key == "dynamical_matrix"
            graph = atomic_graph(cells, model, head)
            out = model(
                graph,
                training=True,
                compute_force=force,
                compute_stress=key.startswith(("elastic_", "tensile_")),
            )
            e = out["energy"].reshape(-1)
            if row["property"] in ("phase", "surface", "gsfe", "tensile",
                                    "elastic_reduced"):
                from .curve_targets import contract

                value = contract(key, h, cells, e, out.get("stress"))
            elif key == "energy_difference":
                value = e[1] - e[0]
            elif key == "eos":
                value = (e - e[h]) / len(cells[0])
            elif key == "defect":
                value = e[1] - h[0] * e[0] - h[1]
            elif key == "migration":
                # Fixed path only. A tied maximum has no unique derivative.
                if torch.count_nonzero(e == e.max()) != 1:
                    raise ValueError("Unresolved migration path maximum")
                value = e.max() - torch.stack([e[0], e[-1]])
            elif key == "elastic_tensor":
                # Cauchy stress derivative d sigma_I / d strain_J in GPa.
                stress = out["stress"].reshape(6, 2, 3, 3)
                delta = (stress[:, 1] - stress[:, 0]) / (2 * h)
                tangent = torch.stack([delta[:, i, j] for i, j in _VOIGT])
                value = (tangent + tangent.T) * (0.5 * EV_PER_ANGSTROM_CUBED_TO_GPA)
            elif row["property"] == "phonon":
                value = _dynamical(out, h)
            elif key == "elastic":
                value = ((e[0] - e[1]) + (e[2] - e[1])) * (
                    EV_PER_ANGSTROM_CUBED_TO_GPA / (cells[1].volume * h * h)
                )
            else:
                n = 3 * len(cells[0])
                forces = out["forces"].reshape(n, 2, n)
                hessian = (forces[:, 0] - forces[:, 1]) / (2 * h)
                roots = e.new_tensor(np.repeat(cells[0].masses, 3)).sqrt()
                value = 0.5 * (hessian + hessian.T) * EV_AMU_ANG2_TO_THZ**2
                value = value / (roots[:, None] * roots[None, :])
            if key == "elastic_tensor":
                target = np.asarray(label["target"], dtype=float)
                if target.shape != (6, 6) or not np.allclose(
                    target, target.T, rtol=0, atol=1e-9
                ):
                    raise ValueError("Use symmetric 6x6 stiffness in GPa")
            term, _ = property_loss({key: value}, {key: label})
            if not term.requires_grad or not torch.isfinite(term):
                raise ValueError(f"Invalid or detached {key} loss")
            if not report:
                terms.append(term)
            if report:
                predicted = value.detach()
                if force:
                    predicted = torch.linalg.eigvalsh(predicted)
                records.append(
                    {**row, "predicted": predicted.tolist(), "loss": term.item()}
                )
        if components:
            return {f"{row['property']}_{i}": term
                    for i, (row, term) in enumerate(zip(rows, terms))}
        return records if report else sum(terms)

    return evaluate
