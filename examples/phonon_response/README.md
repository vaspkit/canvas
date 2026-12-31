# Phonon response and transport examples

Use an installed CANVAS with HDF5, Matplotlib and periodictable.
Each subdirectory is self-contained. Copy one into a fresh working
directory, enter it and run `canvas --run task.in`. No potential file
or additional force calculations are needed.

| Case | Quantity to check |
|---|---|
| [NaCl optics](optics/README.md) | IR, controlled Raman and two coherent probes |
| [Si iterative transport](transport/README.md) | Directional conductivity and projected paths |
| [Si quartic spring](quartic/README.md) | Three four-phonon channels in RTA |

All cases use 300 K. The coarse meshes are intended for reproducibility
checks. See the validation report (local archive `benchmark/phase5c_20261213/README.md`)
for independent references and what the examples establish.
