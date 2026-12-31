"""Run from this directory in a clean copy."""
from canvas import Structure
from canvas.diffraction import run_diffraction

result = run_diffraction(Structure.from_file("POSCAR", backend=None), dict(
    wavelength_a=1.5406, scattering_file="factors.json", output_prefix="si"))
print(result["peaks"][0])
