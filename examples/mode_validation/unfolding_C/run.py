"""Compare CANVAS unfolding with phono3py harmonic modes and Bloch weights."""

import json
from pathlib import Path

import numpy as np
from phono3py.phonon.solver import run_phonon_solver_rust
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from scipy.integrate import trapezoid


from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants
from canvas.unfolding.engine import PhononUnfoldingEngine


OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)


def solve_phono3py(fc, points):
    primitive = fc.primitive
    phonopy = Phonopy(
        PhonopyAtoms(symbols=primitive.elements, cell=primitive.lattice,
                     scaled_positions=primitive.frac_coords, masses=primitive.masses),
        supercell_matrix=np.asarray(fc.supercell_matrix).T, primitive_matrix="P",
    )
    difference = (phonopy.supercell.positions[:, None] - fc.supercell.cartesian_coords)
    difference = difference @ np.linalg.inv(fc.supercell.lattice)
    difference -= np.rint(difference)
    mapping = np.argmin(np.linalg.norm(difference, axis=2), axis=1)
    if (len(np.unique(mapping)) != len(mapping)
            or np.max(np.abs(difference[np.arange(len(mapping)), mapping])) > 1e-9):
        raise ValueError("Could not align the two IFC2 atom orders.")
    phonopy.force_constants = np.ascontiguousarray(fc.ifc[:, :, mapping, :].transpose(0, 2, 1, 3))

    addresses = np.rint(points * 720).astype(np.int64)
    np.testing.assert_allclose(addresses / 720, points, atol=1e-12, rtol=0)
    size, bands = len(points), 3 * primitive.num_atoms
    frequencies = np.zeros((size, bands))
    vectors = np.zeros((size, bands, bands), dtype=complex)
    done = np.zeros(size, dtype=np.byte)
    run_phonon_solver_rust(
        phonopy.dynamical_matrix, frequencies, vectors, done, np.arange(size),
        addresses, np.eye(3) / 720, frequency_conversion_factor=EV_AMU_ANG2_TO_THZ,
    )
    return frequencies, vectors


def graphene():
    checkpoint = json.loads((Path("ifc_checkpoint.json")).read_text())
    structure = checkpoint["primitive"]
    p = Structure(structure["lattice"], structure["elements"], structure["frac_coords"])
    p.pbc = structure["pbc"]
    m = np.asarray(checkpoint["supercell_matrix"])
    sc, idx, shifts = StructureBuilder.make_supercell(p, m)
    fc = StrictForceConstants(p, sc, m, idx, shifts, np.asarray(checkpoint["engine_state"]["ifc"]))
    engine = PhononUnfoldingEngine(fc, {
        "asr_type": "stress_free", "qpoint_mesh": [24, 24, 1],
        "output_prefix": str(OUTPUT / "graphene"), "omega_points": 500,
    })
    gamma, mpoint, kpoint = [0, 0, 0], [.5, 0, 0], [1/3, 1/3, 0]
    result = engine.run([
        ("Γ", gamma, "M", mpoint, 121), ("M", mpoint, "K", kpoint, 121),
        ("K", kpoint, "Γ", gamma, 121),
    ])
    with np.load(Path("graphene_ifc2.npz")) as archive:
        fc.ifc = archive["ifc"]
    reference, _ = solve_phono3py(fc, result.q_coords_frac)
    flags = result.weights > .9
    np.testing.assert_array_equal(flags.sum(axis=1), 6)
    unfolded = result.freqs[flags].reshape(-1, 6)
    np.testing.assert_allclose(unfolded, reference, atol=5e-6, rtol=0)
    np.testing.assert_allclose(result.weights.sum(axis=1), 6, atol=1e-11, rtol=0)
    np.testing.assert_allclose(result.pdos_channels.sum(axis=1), result.total_dos, atol=1e-10)
    finite_q = np.linalg.norm(result.q_coords_frac, axis=1) > 1e-8
    np.savetxt(OUTPUT / "graphene_frequency_errors.dat",
               np.column_stack((result.q_coords_frac, np.max(np.abs(unfolded-reference), axis=1))),
               header="q_x q_y q_z maximum_absolute_frequency_difference_THz")
    gaussian = PhononUnfoldingEngine(fc, {
        "asr_type": "none", "qpoint_mesh": [24, 24, 1], "dos_method": "gaussian",
    })
    omega, dos, _, _, _ = gaussian._compute_unfolded_dos(result.w_grid)
    grid = np.array(list(np.ndindex(24, 24, 1)), dtype=float) / 24
    mesh_frequencies, _ = solve_phono3py(fc, grid)
    sigma = gaussian.dos_smearing
    normalizer = len(grid) * sigma * np.sqrt(2 * np.pi)
    reference_dos = np.array([
        np.exp(-0.5 * ((mesh_frequencies - frequency) / sigma)**2).sum() / normalizer
        for frequency in omega
    ])
    direct_frequencies = np.array([
        gaussian.solver.prim_solver.solve_eigenvalues(q @ p.reciprocal_lattice)[0]
        for q in grid
    ])
    np.testing.assert_allclose(direct_frequencies, mesh_frequencies, atol=5e-6, rtol=0)
    # Bound the DOS error from the measured eigenfrequency differences using
    # max |d Gaussian / d frequency|, including roundoff in the Gamma triplet.
    dos_tolerance = (
        np.abs(direct_frequencies - mesh_frequencies).sum()
        / (len(grid) * sigma**2 * np.sqrt(2 * np.pi * np.e)) + 1e-9
    )
    np.testing.assert_allclose(dos, reference_dos, atol=dos_tolerance, rtol=0)
    np.savetxt(OUTPUT / "graphene_gaussian_dos_compare.dat",
               np.column_stack((omega, dos, reference_dos)),
               header="frequency_THz canvas_DOS phono3py_frequency_reference_DOS")
    return {
        "path_points": len(reference),
        "max_frequency_error_thz": float(np.max(np.abs(unfolded-reference))),
        "minimum_unfolded_finite_q_thz": float(np.min(unfolded[finite_q])),
        "maximum_weight_trace_error": float(np.max(np.abs(result.weights.sum(axis=1)-6))),
        "dos_integral": float(trapezoid(result.total_dos, result.dos_omega)),
        "gaussian_dos_integral": float(trapezoid(dos, omega)),
        "max_gaussian_dos_error_states_per_thz": float(np.max(np.abs(dos-reference_dos))),
        "gaussian_dos_error_bound_states_per_thz": float(dos_tolerance),
    }


(OUTPUT / "comparison.json").write_text(json.dumps(graphene(), indent=2) + "\n")
