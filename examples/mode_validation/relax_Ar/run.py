"""Compare constrained Ar dimer relaxations with the exact LJ stationary point."""

import json
from pathlib import Path

import numpy as np

from canvas import RelaxEngine, Structure
from canvas.potentials.lennard_jones import LennardJonesPotential

epsilon, sigma, cutoff = 0.01032, 3.405, 5.5
distance_ref = 2 ** (1 / 6) * sigma
shift = 4 * epsilon * ((sigma / cutoff) ** 12 - (sigma / cutoff) ** 6)
energy_ref = -epsilon - shift
rows = {}
methods = ("lbfgs", "cg", "sd", "fire", "quickmin", "precon_fire", "fire_lbfgs")
original = Structure.from_poscar("POSCAR")
original.pbc = (False, False, False)
for method in methods:
    result = RelaxEngine(
        original.copy(),
        LennardJonesPotential(epsilon, sigma, cutoff),
        {
            "relax_mode": "positions",
            "optimizer_type": method if method != "fire_lbfgs" else "lbfgs",
            "relax_method": "fire_lbfgs" if method == "fire_lbfgs" else "single",
            "relax_steps": 30000 if method == "sd" else 1500,
            "print_interval": 1000,
            "fire_fmax": 0.001,
            "force_tol": 1e-6,
            "output_prefix": method,
            "auto_plot": False,
        },
    ).run()
    xyz = result.final_structure.cartesian_coords
    distance = float(np.linalg.norm(xyz[1] - xyz[0]))
    np.testing.assert_allclose(xyz[0], original.cartesian_coords[0], atol=1e-10)
    np.testing.assert_allclose(xyz[1, 1:], original.cartesian_coords[1, 1:],
                               atol=1e-10)
    rows[method] = {
        "distance_angstrom": distance,
        "distance_error_angstrom": abs(distance - distance_ref),
        "energy_ev": float(result.final_energy),
        "converged": bool(result.converged),
    }

summary = {"distance_reference": distance_ref, "energy_reference": energy_ref,
           "methods": rows}
Path("comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
for row in rows.values():
    assert row["converged"]
    assert row["distance_error_angstrom"] < 5e-5
    assert abs(row["energy_ev"] - energy_ref) < 1e-9
