"""Run this example from a clean copy."""
from canvas.vibronic import run_vibronic

result = run_vibronic(dict(vibronic_file="data.json", output_prefix="example"))
print(result)
