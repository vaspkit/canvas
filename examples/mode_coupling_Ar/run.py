"""Run a frozen Ar pair scan in a fresh example directory."""
from canvas import Structure
from canvas.mode_coupling import run_mode_coupling
from canvas.potentials import get_potential

result = run_mode_coupling(Structure.from_file("POSCAR", backend=None),
                           get_potential("lj"), dict(modes_file="modes.json", output_prefix="ar"))
print(result["scans"][0]["coefficients"])
