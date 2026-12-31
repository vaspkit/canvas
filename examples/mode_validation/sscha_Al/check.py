"""Check the archived effective Al IFC2 by independent direct Fourier sums."""

import json
from pathlib import Path

import numpy as np
from scipy.constants import angstrom, atomic_mass, electron_volt

from canvas import Structure
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.solver import StrictPhononSolver

with np.load("structures.npz", allow_pickle=False) as source:
    parent = "calculation/fc2_0k_data/"
    mapping = [source[parent + k] for k in (
        "supercell_matrix", "prim_indices", "r_lattice_shifts",
    )]
    cells = []
    for label in ("primitive", "supercell"):
        prefix = parent + label + "/"
        cells.append(Structure(
            source[prefix + "lattice"],
            source[prefix + "elements"].tolist(),
            source[prefix + "fractional_coordinates"],
        ))
primitive, supercell = cells
mass = float(primitive.masses[0])
with np.load("al_force_constants_2nd.npz", allow_pickle=False) as raw:
    blocks = raw["fc2_compact"]
fc = StrictForceConstants(primitive, supercell, *mapping, blocks)
solver = StrictPhononSolver(fc)
metrics = json.loads(Path("metrics.json").read_text())
q = np.array(metrics["q_frac"]) @ primitive.reciprocal_lattice
archive = np.array(metrics["bands_thz"])
conversion = np.sqrt(electron_volt / atomic_mass) / angstrom / (2 * np.pi * 1e12)
# One basis atom, all q points commensurate with the IFC supercell.
delta = supercell.cartesian_coords - primitive.cartesian_coords[0]
fourier = np.einsum("qi,aib->qab", np.exp(1j * (q @ delta.T)), blocks[0])
eigenvalues = np.linalg.eigvalsh(fourier / mass)
direct = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * conversion
native = np.array([solver.solve_eigenvalues(point)[0] for point in q])
np.testing.assert_allclose(native, archive, atol=3e-6, rtol=0)
np.testing.assert_allclose(native, direct, atol=3e-6, rtol=0)
rows = {"max_independent_difference_thz": float(np.max(np.abs(native - direct))),
        "max_archive_difference_thz": float(np.max(np.abs(native - archive))),
        "maximum_frequency_thz": float(native.max()),
        "converged_iterations": metrics["iterations"],
        "rms_updates_thz": metrics["history_rms_delta_thz"]}
Path("comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
