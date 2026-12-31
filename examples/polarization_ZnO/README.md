# Wurtzite ZnO at fixed strain

Run `canvas task.in` or `canvas --run task.json` here after staging the
[field model](../../src/potentials/README.md#electric-fields). The four-site
cell uses a = 3.25 Å and c = 5.21 Å. The supplied `optimized.vasp` is the
fixed-cell relaxation of `polar.vasp` with pt_head, float64 and a force
threshold of 1.0e-5 eV/Å. The comparison structure uses u = 0.375.
Both structures are polar. Their difference is reference-dependent.

Inspect `ZnO_full_polarization.json` and `ZnO_full_BORN`.
The analytic A1 branch at 11.14 THz moves to 14.43 THz for the c-axis
limit. The dielectric zz components are 5.70 (electronic), 3.87 (ionic)
and 9.57 (static). Check stationarity and the full tensor before
using the long-wavelength correction in phonon calculations.
