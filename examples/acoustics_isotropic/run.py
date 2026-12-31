"""Run this example from a clean copy."""
from canvas.acoustics import run_acoustics

result = run_acoustics(dict(acoustic_file="data.json", output_prefix="example"))
print(result)
