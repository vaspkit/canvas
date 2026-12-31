"""Compare five Si DOS settings with Phonopy eigenvalues and SciPy integration."""

from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import trapezoid
from scipy.interpolate import BSpline
from scipy.stats import cauchy, norm
from phonopy import load

from canvas import Structure
from canvas.phonon.dos import PhononDosIntegrator
from canvas.phonon.interchange import read_force_constants
from canvas.phonon.solver import StrictPhononSolver


def linear_dos(grid, values, reciprocal, mesh):
    """Integrate the distribution of a linear interpolant in six simplices."""
    corners = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    signs = np.array([(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)])
    direction = signs[np.argmin(np.linalg.norm(signs @ (reciprocal / mesh), axis=1))]
    start = (1 - direction) // 2
    simplices = [
        start + np.cumsum(corners[[0, *order]] * direction, axis=0)
        for order in permutations([1, 2, 3])
    ]
    edges = np.r_[grid[0], (grid[:-1] + grid[1:]) / 2, grid[-1]]
    mass = np.zeros(grid.size)
    for origin in product(range(mesh), repeat=3):
        for offsets in simplices:
            index = tuple(((offsets + origin) % mesh).T)
            for knots in np.sort(values[index], axis=0).T:
                span = knots[-1] - knots[0]
                if span < 1e-10:
                    bin_index = np.clip(np.searchsorted(edges, knots[0]) - 1,
                                        0, grid.size - 1)
                    mass[bin_index] += 1
                    continue
                spline = BSpline.basis_element(knots).antiderivative()
                lo = np.nextafter(knots[0], knots[-1])
                hi = np.nextafter(knots[-1], knots[0])
                area = spline(hi) - spline(lo)
                cumulative = (spline(np.clip(edges, lo, hi)) - spline(lo)) / area
                mass += np.diff(cumulative)
    return mass / (6 * mesh**3 * np.diff(edges))


primitive = Structure.from_poscar("POSCAR")
supercell = Structure.from_poscar("SPOSCAR")
fc = read_force_constants("fc2.hdf5", primitive, supercell, [3, 3, 3])
solver = StrictPhononSolver(fc)
reference = load(unitcell_filename="POSCAR", supercell_matrix=[3, 3, 3],
                 primitive_matrix=np.eye(3), force_constants_filename="fc2.hdf5",
                 is_symmetry=False, symmetrize_fc=False)
mesh = 5
points = np.array(list(product(range(mesh), repeat=3))) / mesh
reference.run_qpoints(points)
f_external = np.maximum(reference.qpoints.frequencies, 0.0)
f = np.maximum([solver.solve_eigenvalues(q)[0]
                for q in points @ primitive.reciprocal_lattice], 0.0)
frequency_error = float(np.max(np.abs(f - f_external)))
# Use the physical h, converted to eV per THz, for the independent ZPE.
zpe_ref = 0.5 * physical_constants["Planck constant in eV/Hz"][0] * 1e12 * f_external.sum() / len(f_external)
rows = {}
arrays = {}
for method in ("gaussian", "lorentzian", "tetrahedron", "ltm", "blochl"):
    grid, dos, pdos, zpe, stable = PhononDosIntegrator(
        solver, (mesh,) * 3, 0.25, method,
    ).integrate(num_omega=501)
    if method in ("gaussian", "lorentzian"):
        kernel, width = (norm, 0.25) if method == "gaussian" else (cauchy, 0.125)
        profiles = kernel.pdf(grid[None, :], loc=f.reshape(-1, 1), scale=width)
        external = (profiles / trapezoid(profiles, grid, axis=1)[:, None]).sum(axis=0) / len(f)
    else:
        external = linear_dos(
            grid, f.reshape(mesh, mesh, mesh, 6), primitive.reciprocal_lattice, mesh,
        )
    rows[method] = {
        "integral": float(trapezoid(dos, grid)),
        "reference_integral": float(trapezoid(external, grid)),
        "max_dos_error_per_thz": float(np.max(np.abs(dos - external))),
        "pdos_sum_error_per_thz": float(np.max(np.abs(dos - pdos.sum(axis=1)))),
        "zpe_ev_cell": zpe,
        "reference_zpe_ev_cell": zpe_ref,
        "max_phonopy_frequency_error_thz": frequency_error,
        "stable": stable,
    }
    arrays.update({method + "_grid": grid, method + "_canvas": dos,
                   method + "_reference": external})
Path("dos_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
np.savez_compressed("dos_curves.npz", **arrays)
for row in rows.values():
    assert row["stable"]
    assert abs(row["integral"] - 6) < 1e-7
    assert row["max_dos_error_per_thz"] < 1e-6
    assert row["max_phonopy_frequency_error_thz"] < 0.1
    assert row["pdos_sum_error_per_thz"] < 1e-7
    assert abs(row["zpe_ev_cell"] - zpe_ref) < 1e-5
