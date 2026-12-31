# Tetragonal PbTiO3 response

Run `canvas task.in` or `canvas --run task.json` in this folder with the
[local field model](../../src/potentials/README.md#electric-fields).
Both files describe the same five-site cell at a = 3.90 Å and c = 4.15 Å.
The polar coordinates are prescribed. The reference is centrosymmetric.

In `PbTiO3_full_polarization.json`, the signed ΔPz is about 0.88 C/m².
The largest discrepancy between displacement-derived and differentiated
Born charges is about 9.03e-6 e. The phonon calculation detects an unstable
optical branch. The example deliberately retains this diagnostic.
Do not infer a stable static permittivity or an equilibrium polarization.
