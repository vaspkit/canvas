# Displaced harmonic emission

Use **canvas --run task.json** in the [oscillator example](../../examples/vibronic_oscillator/)
or **run_vibronic(dict(vibronic_file="data.json"))**. The output suffix is
**_vibronic.json**. Supply externally established ground and excited minima
(eV) with matched charge, reference, spin labels and ordered atomic positions
(Å). Unwrap and align the configurations first. The model requires one
shared set of real, orthonormal mass-weighted eigenvectors and positive
frequencies in THz spanning the internal displacement. Specify the common
harmonic source and whether minima include zero-point energy. Identical
curvatures imply a vanishing zero-point difference.

At 0 K, $S_j=\omega_j \Delta Q_j^2/(2\hbar)$ with SI mass-weighted
coordinates after removing rigid translation. The relaxation on either
surface is $\sum_j S_j\hbar\omega_j$. Its double is the vertical Stokes
shift. The shared coordinate runs from the lower minimum to the upper one.
Energies on the path reference the lower minimum. The spectrum is a
Franck–Condon stick distribution with independent Poisson progressions.
The first line is the zero-phonon transition with weight $\exp(-\sum_j S_j)$.
Nonpositive photon energies and truncated tails are reported separately.
The small-mode solver limits the product to 500,000 sticks. It excludes
different curvatures, mode mixing, radiative matrix elements, photon
density factors and instrumental broadening. No excited surface is inferred
from a ground-state potential. See checks (external reference `src/tests/test_vibronic_modes.py`).

## Figures

The shared plot configuration controls the output format, style and layout.
Run with `--result-file receipt.json` to retain the scientific arrays for
replay. With the default split layout, each property has its own file.
Disable automatic output using `auto_plot = false` in the plot section.

## Rotated harmonic wells

An explicit excited_harmonic object enables a separate Duschinsky calculation.
Supply its source, frequencies_thz, mass_weighted_modes and max_total_quanta.
The upper and lower modes must span the same internal subspace. Provide
matched site_ids for repeated species. A common energy reference is required.
If include_zpe is false, the excited minus ground harmonic zero-point energy
is added to the minimum gap exactly once. Spectra retain the truncated tail
without renormalization. Separate ground and excited relaxation energies
replace the equal-curvature Poisson description. See the reproducible
h-BN fragment in the quadrature test (external reference `src/tests/test_displaced_wells.py`).
This example uses analytic electronic wells and makes no experimental claim.


## Thermal emission in two mapped mode bases

Keep the original lower and upper state identities and provide both sets of
mass-weighted modes in the same atom order. The upper harmonic occupations are
thermal. The cutoff bounds the sum of initial and final quanta. Check `omitted_tail`
and `nonpositive_weight` before comparing line strengths. No optical matrix element,
excited electronic state or linewidth is inferred.

Run the [thermal_emission request](../../examples/analysis_controls/thermal_emission/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
