# Size checks for dislocation glide paths

See the [Python example](../../src/dislocation/README.md) and use this task file.
Use independently identified, relaxed paths with matching glide coordinates
in Å and equivalent line motion. One line assumes open transverse edges.
Two lines assume a verified neutral periodic dipole. The module cannot
infer the signs from total energies. The example yields 0.04 eV/Å.
An unresolved size or closure check withholds the barrier and stress.
A sampled slope is sensitive to path spacing. No core energy is inferred.

Run `python run.py` or use the equivalent INI input in `task.in`.
Reports are written in the current working directory.

For the two property figures use `python run.py` with automatic plots
enabled. The profile plot combines all transverse sizes at the same displacement coordinates. The closure plot reports absolute endpoint mismatch even when the barrier is withheld. To change the format,
place `figure_format = png` in `plot.in` in the working directory.
