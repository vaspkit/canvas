# Harmonic force constants with automatic differentiation

This single-site FCC test uses the Ar mass with a reduced Lennard-Jones
fixture (epsilon 0.2 eV, sigma 1 Å, cutoff 2.95 Å). The frequencies are for
testing the derivative calculation. Do not interpret them as experimental
argon data. PyTorch is required for the automatic path.

From a clean copy of this directory run **one** of the following commands.
Use separate directories to compare runs because they share output names.

```sh
canvas task.in
canvas --run task.json
python run.py
```

The Python example reads the JSON deck and calls the public Python API.
All three use the same unrelaxed cell, 2 × 2 × 2 supercell, reciprocal
acoustic sum rule and explicit `derivative_method = autodiff`.
Inspect `ar_force_constants.txt` and `ar_phonon_band.dat`. The three
translations are zero at Gamma to printed precision. The next point,
(1/28, 0, 0) in primitive reciprocal coordinates, gives 1.430562,
1.430562 and 3.117081 THz in the CPU float64 check.

To compare with displacement sampling, change `derivative_method` to
`finite_difference` in a separate copy. The finite step introduces
truncation error. Do not resume a checkpoint made using a different
derivative method. See the [method guide](../../src/potentials/README.md).
