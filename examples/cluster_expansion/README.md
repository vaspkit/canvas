# Binary pair cluster expansion

See the [Python example](../../src/cluster_expansion/README.md) and use this task file.
Use one fixed binary sublattice and supply its pair orbits explicitly.
Rows are ordered site occupations. The fitted columns are a constant, mean
spin and one mean product per orbit, with multiplicities absorbed into the
coefficients. Use common per-atom energy references. Keep related rows in
one group and map every structure to the parent before fitting.
The example ring has coefficients 0.1, 0.2 and 0.3 eV/atom. Held-out
predictions and feature-range flags depend only on training folds.
No automatic symmetry identification or reconstructed lattices are assumed.

Run `python run.py` or use the equivalent INI input in `task.in`.
Reports are written in the current working directory.

For the two property figures use `python run.py` with automatic plots
enabled. Basis index zero is the intercept. Index one is the point term. Subsequent entries follow the pair-orbit order. The dashed diagonal represents exact prediction. To change the format,
place `figure_format = png` in `plot.in` in the working directory.
