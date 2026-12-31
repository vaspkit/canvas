# Powder X-ray diffraction

Copy the [silicon example](../../examples/diffraction_Si/) to a fresh
directory and run **canvas --run task.json**. From Python, pass a fully
occupied periodic CANVAS structure to **run_diffraction(struct,
dict(wavelength_a=1.5406))**. The wavelength in Å is required. Without
a scattering file the result is a list of geometric candidates. It includes
possible absences, leaves intensities undefined and produces no intensity plot.

For weighted peaks specify **scattering_file** as JSON containing a
nonempty **source**, a strictly increasing **s_inv_a** array (Å⁻¹), and
**factors**, mapping each element to real X-ray factors in electrons sampled
on the same grid. Check data licensing and the wavelength range before use.
Linear interpolation is confined to the table. The implementation includes
no external factor database, partial occupancy, thermal motion, anomalous
terms, instrument broadening, texture or multiple scattering.

The [IUCr structure factor](https://dictionary.iucr.org/Structure_factor)
and [powder intensity convention](https://journals.iucr.org/j/issues/2023/03/00/dv5004/index.html)
use $1/d=|hA^{-T}|$ for row lattices, $s=1/(2d)$ and
$2d\sin\theta=\lambda$. Here the relative powder intensity is proportional to

$$
\frac{1+\cos^2(2\theta)}{\sin^2\theta\cos\theta}
\left|\sum_j f_j(s)\exp(2\pi i h\cdot x_j)\right|^2.
$$

Here $x_j$ is fractional. Every signed hkl is counted. Amplitudes below
$10^{-12}\sum_j|f_j|$ are treated as systematic cancellations. Peaks
within **merge_tolerance_deg** (default 0.00001° from the first reflection)
sum intensities and retain every index. The first reflection sets the
reported position. **two_theta_max** defaults to 90° and must be below 180°.
The strongest included weighted peak is 100%. The prefix gains
**_diffraction.json**, **_diffraction.dat** and, for weighted data with
plotting enabled, a figure governed by the shared plot settings.
Analytic checks (external reference `src/tests/test_diffraction_peaks.py`) cover a silicon
diamond and NaCl, including a change of cell. An indistinguishable powder
pattern alone cannot identify a unique crystal.

## Small-cell reverse Monte Carlo

**reverse_monte_carlo** moves one random site at a time with a symmetric
Gaussian displacement of standard deviation **move_a** per axis. Every
starting structure has the same fully occupied cell and formula.
The objective sums weighted $\chi^2$ over training profiles with positive
per-bin uncertainty. Each profile needs a distinct source label. Check
actual measurement independence, including correlations between transforms,
before fitting. The hard **minimum_a** cutoff applies to distinct sites.
An optional potential adds **energy_weight_per_ev** times total cell energy.
Acceptance is $\min(1,\exp(-\Delta\mathrm{cost}/2))$.

For **xrd**, use angles in degrees, a Gaussian width in degrees and a
weighted diffraction request covering the tails. Each stick contributes
a Gaussian with peak height equal to its relative intensity. For **rdf**
use the periodic, all-atom volume-normalized radial distribution on a
uniform grid up to **r_max_a**. Match observations to the **predict_profile**
axis. Held-out profiles are evaluated only on returned candidates.
The best structure per start is retained even for indistinguishable fits.
These short-chain candidates provide no proof of uniqueness, mixing or
experimental fidelity. Partial occupancies, neutron factors and EXAFS
are excluded. See the worked controls (external reference `src/tests/test_reverse_powder.py`).

Use the optional license field in a factor table to retain attribution with
its source and SHA-256. Never assume an unspecified redistribution license.
For a finite fragment, debye_cluster uses unwrapped angstrom coordinates,
real coherent nuclear lengths in fm, Q in rad/angstrom, and optional
independent occupancy probabilities. The self term uses p, not p squared.
This finite fragment has no periodic images. For reverse Monte Carlo pass
kind=debye, lengths_fm by species and q_inv_a. Use consistent unwrapped
images within a padded cell. Inspect each returned candidate, including its
coordination histogram when coordination_cutoff_a is given. Blind profiles
do not enter the objective. Relative peak heights use illustrative weights
in our tests, without assuming experimental instrument calibration.
