# Bulk and surface acoustics

Try **canvas --run task.json** in the [isotropic example](../../examples/acoustics_isotropic/).
Use **run_acoustics(dict(acoustic_file="data.json"))** or call
**acoustic_waves(data)** directly. Supply stable fixed-field stiffness
(GPa), relaxed piezoelectric stress coefficients (C/m²), fixed-strain
relative permittivity, and density (kg/m³) for the same state and axes.
Use engineering order xx, yy, zz, yz, xz, xy. The suffix is **_acoustics.json**.

Each cut specifies a Cartesian direction. Bulk polarization vectors are
rows in ascending open-wave speed order. The electric correction to the
Christoffel matrix is $gg^T/(n^T\epsilon n)$ with $g_i=n_j e_{jik} n_k$
and absolute permittivity. Scalar impedance is density times phase speed.
To build a slowness surface supply the corresponding cuts. Track degenerate
subspaces across directions. For a single tracked mode use
**temperature_coefficient(temperature_k, speed_m_s)** in K⁻¹.

For a free half-space supply **inward_normal** perpendicular to propagation
and an exterior relative permittivity. In the [surface impedance approach](https://www.wias-berlin.de/people/mielke/papers_SAVE/FuMi2oc02.pdf)
the solid occupies positive depth. The four partial waves have positive
imaginary normal wavenumber. The traction vanishes for both short
(zero potential) and open (potential and normal electric displacement
continuous with a decaying exterior field) boundaries. The first resolved
subsonic zero of the least impedance eigenvalue gives the reported root.
$K^2_\mathrm{eff}=2(v_\mathrm{open}-v_\mathrm{short})/v_\mathrm{open}$.
Missing roots may be leaky, numerically unresolved or outside the search
window starting at 0.2 times the lowest open bulk speed. Leaky roots,
electrode loading, loss and plates are excluded. Check decay and normalized
boundary residuals. See analytic tests (external reference `src/tests/test_acoustic_waves.py`).

## Figures

The shared plot configuration controls the output format, style and layout.
Run with `--result-file receipt.json` to retain the scientific arrays for
replay. With the default split layout, each property has its own file.
Disable automatic output using `auto_plot = false` in the plot section.


## Guided and outgoing shear-horizontal waves

Use isotropic layers from top to bottom above a semi-infinite substrate. The surface
mass is in kg/m² and the wavelength in m. The convention $\exp(i k x-i\omega t)$
selects decay or outward power into increasing depth. Refine the scan to separate
bound roots. Complex speed seeds `[real, imag]` search for temporal leakage at real
wavenumber. The lossless SH model omits electrode stiffness and piezoelectric
coupling between wave polarizations.

Run the [layered_sh request](../../examples/analysis_controls/layered_sh/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
