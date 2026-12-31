# Harmonic phonons and effective force constants

Use `canvas.phonon.PhononEngine` to compute second-order force constants
(IFC2), dispersion, polarizations, velocities, projected densities of
states and harmonic thermodynamics. Use [canvas.anharmonic](../anharmonic/README.md)
for cubic force constants, three-phonon scattering and the Boltzmann
transport equation. The older `canvas.phonon.anharmonic` extractor has a
separate API.

![Harmonic vibrations — IFC2 source, Dynamical matrix, Phonon modes, Spectra](figures/phonon.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Primitive structure and boundary conditions] --> B[Optional relaxation]
    A --> I[Read aligned IFC2]
    B --> C[Central finite displacements]
    C --> D[Reconstruct and constrain IFC2]
    D --> E[Optional thermal sampling and fit]
    E --> F[Optional point group average and ASR]
    D --> G[Dynamical matrix]
    F --> G
    I --> G
    G --> H[Path modes and group velocities]
    G --> J[Mesh eigenpairs]
    H --> K[Mode labels, projections and animations]
    J --> L[Total and projected DOS]
    J --> M[Atomic displacement parameters]
    L --> N[Stable spectrum thermodynamics]
```

</details>

## First calculation

Copy the [Ar POSCAR](../../examples/anharmonic_transport/Ar/POSCAR)
to an empty working directory. The following small calculation uses the
same Lennard-Jones model and fixed cell as the transport tests.

```python
from canvas import Structure
from canvas.phonon import PhononEngine
from canvas.potentials.empirical import LennardJonesPotential

engine = PhononEngine(
    Structure.from_poscar("POSCAR"),
    LennardJonesPotential(cutoff=4.5),
    auto_relax=False,
    supercell_matrix=[3, 3, 3],
    finite_disp=0.0025,
    displacement_symmetry=True,
    asr_mode="simple",
    calculate_velocity=True,
    calculate_dos=False,
    auto_kpath=False,
    qpath_segments=[["G", [0, 0, 0], "X", [0.5, 0, 0.5], 5]],
    output_prefix="ar",
    auto_plot=False,
)
result = engine.run()
print(result.bands.shape, result.velocities.shape)
print(result.fc_data.ifc.shape)
```

Use `engine.extract_ifc()` alone for a `StrictForceConstants` object
without band or DOS output. The engine also accepts a parameter dictionary.
In [TDEP.in](../../examples/anharmonic_transport/Ar/TDEP.in), change
`phonon_method` to `fd` for a zero-temperature calculation. Use
`canvas --run TDEP.in` for the original finite-temperature example. See
[the schema](schema.py) for parameter names, defaults and aliases.
Python, INI, JSON, direct command flags and MCP use the same task controls.

## Central displacements and acoustic sum rule

For primitive site $i$, supercell site $j$ and Cartesian axes $\alpha,\beta$,

```math
\Phi_{i\alpha,j\beta}
=-\frac{\partial F_{j\beta}}{\partial u_{i\alpha}}
\simeq-\frac{F_{j\beta}(+h\,e_{i\alpha})-
             F_{j\beta}(-h\,e_{i\alpha})}{2h},\qquad
\sum_j\Phi_{i\alpha,j\beta}=0 .
```

The compact IFC2 has units of eV/Å². The last equality expresses
translational invariance. For a stable crystal it gives three uniform
translations at zero frequency at the zone center. It imposes no
condition of stability at finite wavevector.

| Parameter | Meaning |
| --- | --- |
| `supercell_matrix` | Repeats, default `[4,4,4]`, or a full integer matrix. Check convergence with cell size. |
| `auto_relax` | Enabled by default. A vacuum gap above 8 Å selects positions only. For a free sheet, relax the periodic axes with RELAX first, check the in-plane stress and use the relaxed cell with `auto_relax = false`. A failed pre-relaxation stops `stress_free` calculations. |
| `finite_disp` | Central displacement in Å, default 0.01. Check force noise and truncation error separately. |
| `displacement_symmetry` | Enabled by default for eligible calculators. Reduces finite displacements or the number of AD products for harmonic FC2. |
| `symmetry_prec`, `symmetry_check` | Structural tolerance in Å, default `1e-5`. Optional force covariance checks cost up to four calls and restore the full schedule on disagreement. |
| `asr_type` or `asr_mode` | `simple` by default. `simple` and `iterative` use the same coupled pair and translation projection for IFC2. `none` disables it. |
| `reciprocal` ASR | Corrects the zone-center translation block after pair symmetrization, retaining the other commensurate blocks. |
| `stress_free` ASR | Additional rotational and zero-stress constraints for stress-free FD references. Do not use for a strained reference or a TDEP fit. |
| `resume_calc` | Reuse raw completed displacement pairs from a compatible checkpoint. Use one directory per calculation. |

See [displacement reconstruction](DISPLACEMENT_SYMMETRY.md) for the
operation filter, rank and condition checks, open directions and restarts.
When reading `input_fc_file`, supply the matching `ifc_supercell_file`
for external atom ordering. Native NPZ and Phonopy text/HDF5 are supported.
Set `asr_mode=none` to preserve the imported harmonic tensor. For
`[ANHARMONIC]`, imported IFCs are preserved by default.

At exactly Γ, when the acoustic sum rule has been applied and the translation
residual is consistent with floating-point roundoff, the solver assigns
exact zero frequency to the three mass-weighted rigid translations. It solves
the remaining modes in the orthogonal subspace and retains their signed
frequencies. The band path, frequency-only solver, and DOS mesh use the same
rule. Near-Γ points and runs with the acoustic sum rule disabled use the usual
eigensolver.

## CPU workers

For a CPU potential, use the same global settings in a task file or pass
the fields to the Python engine. Guard Python process startup with
`if __name__ == "__main__":`.

```ini
[execution]
parallel_backend = "multiprocessing"
num_workers = 2
cpu_threads = 1
inference_batch = 1
```

Finite differences use ordered force evaluations. Only a complete signed
pair can advance a checkpoint. Automatic differentiation uses one process
and supports Hessian row batching where applicable. A stochastic TDEP fit
draws its random displacements before dispatch and fits the whole ensemble
in order. Keep `num_workers = 1` and `inference_batch = 1` for a continuous
TDEP MD trajectory, with `parallel_backend = "auto"` or `"serial"`.

With imported force constants, CPU workers solve independent path points
or mesh blocks. Keep `inference_batch = 1` for this route. A single native
Fourier block stays local. Band connections, symmetry checks, full-grid
tetrahedra and output still use the input q order. Live force calculations
keep this solver stage serial to avoid nested pools.

## Finite-temperature effective IFC2

![Effective harmonic forces — Use stochastic displacements or equilibrated NVT frames to fit effective IFC2.](figures/phonon_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Thermal sampling supplies a displacement and force fit relative to the reference force constants.
    A["Start from harmonic IFC2"] --> B{"Sampling mode"}
    B -->|NVT at positive temperature| C["Discard equilibration and align positions and forces"]
    C --> D{"At least two frames remain?"}
    D -->|No| X["Increase sampling or reduce the discard interval"]
    D -->|Yes| E["Fit centered forces relative to the harmonic reference"]
    B -->|Stochastic| F{"Classical canonical sampling at zero kelvin?"}
    F -->|Yes| Y["Return the harmonic baseline"]
    F -->|No| G["Sample displacements and evaluate forces"]
    G --> E
    E --> H["Apply selected spatial symmetry and acoustic constraints"]
    H --> I{"Another stochastic iteration needed and allowed?"}
    I -->|Yes| J["Mix the current and fitted tensors"]
    J --> G
    I -->|No| K["Return the fit and its convergence status"]
```

</details>

Set `phonon_method=tdep`. The default stochastic run uses a harmonic
reference at `temperature_k=300` K, `tdep_samples=40` and a baseline
ridge penalty `tdep_ridge_alpha=1e-4`. For trajectory sampling choose
`tdep_mode=md`, a step size, equilibration length and recording stride.

For MD sampling keep the finite-displacement checkpoint and the separate
`<checkpoint>.md.json` state with its trajectory history. The child run
must see the original structure, potential and thermal controls. On a
valid restart, completed force pairs and saved frames are reused. A
terminal replay needs no new force call. Keep the files together even
when automatic plotting is disabled. The
restart checks (local archive `benchmark/scenarios/r6/README.md`) measure force
counts on interrupted and uninterrupted runs.

With centered samples $U,F$ and the reference tensor $\Phi_0$, the
force law and fit for rows of force and displacement samples are

```math
F\simeq -U\Phi^T,\qquad
\min_{\Phi}\|F+U\Phi^T\|_F^2+\alpha\|\Phi-\Phi_0\|_F^2 .
```

`tdep_symmetrize=True` averages the fitted blocks over the compatible
reference space-group operations. In the row-vector convention let $R_g$
rotate a Cartesian vector and $P_g$ map an atom to its target. Each
operation contributes $R_g^T\Phi_{ij}R_g$ at $(P_g i,P_g j)$. Reanchor
the first site at its home image and average all contributions. Enabled
ASR constraints follow this step. The default is false. This operation
does not reduce the number of thermal snapshots.

Inspect `engine.tdep_diagnostics` for fit quality, compatible operations
and iteration convergence. See [TDEP](TDEP.md) for the sampling covariance,
quantum occupation, iteration scheme, diagnostics and limitations.
Si and Ar checks (local archive `benchmark/transport_20261212/README.md`) compare
the projected fit against an explicit full-supercell space-group average.

## Modes, observables and files

The periodic eigenvector convention uses Bravais translations $L$.
Average the phase over tied shortest images of each pair.

```math
D_{i\alpha,j\beta}(q)=
\frac{\sum_L\Phi_{0i\alpha,Lj\beta}
  \langle e^{\,i q\cdot L}\rangle}{\sqrt{m_i m_j}},
\quad De_\lambda=\omega_\lambda^2e_\lambda,\quad
\nu_\lambda=\omega_\lambda/(2\pi),\quad
v_\lambda=\nabla_q\omega_\lambda .
```

- Supply `atomic_masses` in amu in primitive order to override masses.
  For a polar three-dimensional crystal, `nac_born_file` selects the
  Wang non-analytic correction. `nac_direction` specifies the limiting
  direction in reciprocal fractional coordinates.
- `auto_kpath` selects the path. Explicit `qpath_segments` allow custom
  paths. Optional `sort_bands` follows mode overlaps. Signed cyclic THz
  frequencies are in `result.bands`. Imaginary modes have negative values.
  Inspect `*_phonon_band.dat`, `*_phonon_modes.txt` and
  `*_phonon_modes_irreps.txt`. An unresolved representation may be `N/A`.
- `calculate_velocity=True` saves `*_phonon_velocity.dat`. In memory
  `result.velocities` has Cartesian components in m/s.
  [PhononVelocityEngine](velocity.py) also estimates acoustic sound
  velocities and the Cahill minimum thermal conductivity.
- `calculate_dos=True` uses `qpoint_mesh` (default `[20,20,20]`).
  Mesh reduction via `mesh_symmetry` is independent of displacement
  reduction and is off by default. `qpoint_shift` sets the shift.
  `smearing_method` selects tetrahedra, Gaussian or Lorentzian broadening.
  `*_phonon_dos.dat` contains the DOS and projections. Atom selections
  group PDOS and fat-band channels. Check $\int g(\nu)d\nu=3N$ states
  per primitive cell with $N$ atoms.
  For a sheet use, for example, `qpoint_mesh = [24, 24, 1]` and for a
  wire use `[24, 1, 1]` with matching periodic flags. The solver samples
  only periodic directions. Tetrahedra require at least two samples along
  each periodic axis. Replicating values along an open axis leaves the
  interpolant constant there and integrates out that coordinate.

  **Frequency bins.** For `tetrahedron` and `ltm`, the exported density
  at node $i$ is the average over its frequency cell. Interior boundaries
  $b_i$ are midpoints of adjacent nodes, with outer boundaries at the first
  and last nodes. For cumulative weight $N_X$ of a vertex observable $X$,

  $$
  g_{X,i}=\frac{N_X(b_{i+1})-N_X(b_i)}{b_{i+1}-b_i}.
  $$

  Each clipped simplex contributes its volume fraction times its mean
  vertex observable. A flat mode on the first boundary is included in
  the first cell. A peak on an interior boundary belongs to the left cell.
  Negative-frequency mass outside the window stays excluded. For `blochl`
  the cumulative projection includes the [Blöchl correction](https://doi.org/10.1103/PhysRevB.49.16223)
  $D_T(b)\sum_i X_i(\bar\nu_T-\nu_i)/10$ per normalized tetrahedron,
  with section density $D_T$ and mean vertex frequency $\bar\nu_T$.
  Signed corrections cancel for a complete partition. Total DOS is
  unchanged by this correction. Use `ProductionBlochlEngine.integrate`
  for point values and IDOS, or `integrate_bins` for quadrature.
  Check convergence of peak shapes and thermal properties separately.
- For a stable spectrum, `result.compute_thermal_properties()` integrates
  $g(\nu)$ with $x=h\nu/(k_BT)$ and $n=1/(\exp x-1)$.
  Per mode, $U=h\nu(n+1/2)$, $F=h\nu/2+k_BT\ln(1-e^{-x})$,
  $S=(U-F)/T$ and $C_V=k_B x^2 n(n+1)$. The zero-temperature energy is
  the zero-point sum. `*_phonon_thermo.dat` uses the reported molar
  units per mole of primitive cells. Significant imaginary modes suppress
  thermodynamic export. A sampled path alone cannot establish stability.
- `calculate_adp=True` writes `*_phonon_adp.txt`. Use `animate_band`,
  `animate_qpoint` and `animate_format` to export mode visualizations.
  The result also exposes `sample_quantum_velocities`.
- Generated IFC2 defaults to `*_force_constants.txt`. Use
  `output_fc_file="fc.npz"` for native array storage. Set
  `[PLOT] auto_plot=.FALSE.` for data-only runs.

The [mode classifier](classifier.py) works on a frequency subspace at a
time. A trace over that subspace is invariant under rotations of its
eigenvector basis. A numerical small-representation label is local to
the chosen little group and convention.

![Mode symmetry — Little group, Site operators, Characters, Irrep labels](figures/phonon_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The classifier checks the little group, constructs representations and tests character decompositions.
    A["Identify operations preserving q modulo reciprocal vectors"] --> B{"Table and closed operation set available?"}
    B -->|No| X["Record an unresolved assignment"]
    B -->|Yes| C["Build site permutations and Bloch phases"]
    C --> D{"Standard point-group classes applicable?"}
    D -->|Yes| E["Use the matching character table"]
    D -->|No| F["Construct small representations at q"]
    F -->|Construction failed| X
    F -->|Available| G["Trace the operators over each frequency cluster"]
    E --> G
    G --> H{"Subspace and multiplicities consistent?"}
    H -->|No| X
    H -->|Yes| I["Report labels and dimensions"]
```

</details>

## Site participation

Set `calculate_localization = true` in `[phonon]` to export
`*_localization.dat` and, when plotting is enabled, a PDF. In Python call
`result.participation()` for weights, PR and IPR. For displacement weights
use `displacement=True`. The default uses mass-weighted eigenvectors.

![Site participation — Eigenmodes, Site weights, Projector average, Localization](figures/phonon_4.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Eigenvector columns] --> B[Site projections]
    B --> C[Average degenerate projectors]
    C --> D[Optional inverse mass and normalization]
    D --> E[PR and IPR]
```

</details>

For a normalized column $e$, $w_i=\sum_\alpha |e_{i\alpha}|^2$.
Average weights across adjacent frequency gaps up to `tolerance_thz`
(default 1e-5 THz). This gives a basis-independent subspace average.
Displacement weights divide the averaged weights by mass and renormalize.
$\mathrm{IPR}=\sum_i w_i^2$ and $\mathrm{PR}=1/(N\,\mathrm{IPR})$.
A single occupied site gives PR $1/N$ while uniform participation gives 1.
`examples/research/modes.py OUTPUT` reuses the stored transport eigenstates.

### Frequency-resolved participation on a band path

With `calculate_localization = true`, `*_localization_spectrum.dat`
also provides the two frequency edges in THz, count, mean PR and mean
IPR in 100 equal-width bins. Means are sums over modes divided by the
bin count. Empty bins contain NaN. The last interval includes the upper
edge. Negative frequencies retain their sign. Use
`canvas.phonon.localization.localization_spectrum(result.bands,
result.participation(), bins=40)` to change the bin count in memory.
Discontinuous path separators remain NaN in the original arrays and
contribute no modes. Other nonfinite eigenvectors are rejected.
Every sampled path mode counts once. The resulting histogram depends on
path sampling and cannot replace a Brillouin-zone DOS.

## Mode analysis

Start with the [three self-contained examples](../../examples/phonon_modes/).
In a copy of `bulk/`, run `canvas --run task.in`. Inspect
`sample_gruneisen.dat` for the two side frequencies and their assignment scores.
The following keys belong to `[phonon]` or the JSON `phonon` object.
Pass the same keys to `PhononEngine` in Python. The CLI uses
`--phonon.calculate-gruneisen true` and corresponding hyphenated names.
For MCP supply the JSON document to the authorized execution tool.

![Volume sensitivity — Compare modes at the reference and two adjacent volumes at fixed reduced wave vector.](figures/phonon_5.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Reference IFC2 and signed path modes] --> B[Atomic circular and Cartesian projections]
    A --> C[Track unstable branches on continuous segments]
    A --> D[Two fixed-volume IFC2 calculations]
    D --> E[Project derivative and match side modes]
    E --> F[Mode Grüneisen map and optional mesh histogram]
    E --> G[Three-volume soft-mode traces]
    C --> G
    C --> H[Commensurate plus and minus seeds]
    H --> I[Optional fixed-cell relaxation of both signs]
```

</details>

| Key | Default | Effect |
|---|---|---|
| `calculate_gruneisen` | false | Compute two additional bulk FD force-constant sets and match modes at fixed reduced q. |
| `volume_step` | 0.01 | Fractional volume change h in (0,1), not a lattice strain. |
| `calculate_polarization` | false | Resolve atomic, element and total Cartesian weights, circular components and angular momentum. |
| `polarization_axis` | z | Cartesian x, y or z. |
| `track_soft_modes` | false | Retain every path branch containing a significant imaginary frequency. |
| `soft_threshold` | 0.05 | Positive threshold in THz for this analysis. Does not alter the existing stability test. |
| `freeze_soft_mode` | false | Freeze the lowest signed unstable path mode in both directions. |
| `soft_mode` | None | One-based [path point, band] in the original output, including path separators. Specifying a pair requests freezing. |
| `soft_amplitude` | 0.1 | Maximum real atomic displacement in Å. |
| `relax_soft_mode` | false | Also freeze and relax both seeds at fixed cell, using the existing force tolerance in eV/Å. |

### Mode Grüneisen parameters and matching

The reference volume is the cell used for the original IFC2 calculation.
Scale its lattice by $(1\pm h)^{1/3}$. With `auto_relax = true` the initial
structure undergoes the usual pre-relaxation. Each side then relaxes only
internal coordinates with its lattice held fixed. Nonconvergence stops the
scan. With `auto_relax = false` all three cells use fixed fractional
coordinates. Use native finite displacements and a potential. A single
imported IFC set, fixed NAC data, TDEP and nonperiodic directions do not
supply the required three comparable bulk matrices.

In the Bravais translation gauge use $D=E\,\mathrm{diag}(\nu|\nu|)E^\dagger$
in THz², with signed frequencies and mass-weighted column eigenvectors.
For each reference subspace $U$ diagonalize

$$
B=U^\dagger\frac{D_+-D_-}{2h}U,\qquad
\gamma_j=-\frac{\lambda_j(B)}{2\nu_j^2}.
$$

This is a central derivative with respect to fractional volume.
Frequencies at or below $10^{-5}$ THz have undefined γ (NaN). Preserve
negative side frequencies. Check step and IFC convergence, particularly
near instabilities. See the [Phonopy reference method](https://phonopy.github.io/phonopy/gruneisen.html).
Group adjacent sorted frequencies within $10^{-5}$ THz. Maximize summed
squared overlaps by global assignment. Average scores within unresolved
spaces and use individual overlaps only to break ties. Report the projection
onto the matched side space. A small score indicates mixing or unreliable
tracking. Individual labels inside an unresolved space are conventional.

`*_gruneisen.dat` holds q and band numbers, distance (Å⁻¹), reference THz,
γ, then the one-based side index, overlap and THz for compression and
expansion. Python exposes `mode_gruneisen`, `volume_matches` and
`mode_volumes` in Å³. The side indices refer to ascending side frequencies.
With DOS enabled, `*_gruneisen_dos.dat` and `gruneisen_dos` use 100 equal
bins on the shifted full mesh. The positive-mode count density and signed
weighted density are $\sum_{qj\in b}(1,\gamma_{qj})/(N_q\Delta\nu_b)$.
This histogram excludes undefined γ and uses no tetrahedral interpolation.
It requires three diagonalizations per mesh point in addition to the usual DOS.

### Soft modes and distorted candidates

![Unstable modes — Signed modes, Soft branches, Opposite seeds, Final geometries](figures/phonon_5_soft.svg)

Significant instability means $\nu<-\mathrm{soft\_threshold}$. Within a
connected segment the assignment uses the atomic gauge
$e^{-i\mathbf q\cdot\tau_a}e_a$. Restarts occur at NaN separators.
`*_soft_modes.dat` and `soft_branches` contain segment start, tracked branch,
path index, original band, THz, overlap and instability flag. An empty table
means no qualifying branch on this path. When both analyses are active
`*_soft_volumes.dat` adds signed THz at the three volumes for the same
reference points. The scan follows branches selected at the central volume.

For the selected mode choose the phase φ of its largest mass-corrected
component. Construct $u_{aR}=\mathrm{Re}[e_a e^{i(\mathbf q\cdot R-\phi)}]/\sqrt{m_a}$
and apply $\pm A u/\max |u_{aR}|$. The smallest diagonal repeat per axis must
close the phase within $10^{-6}$ cycles in at most 12 repeats. Choose a
commensurate path point if the automatic minimum fails. An invalid or stable
selection stops freezing. A degenerate mode supplies one possible distortion
from the original eigenbasis. Other linear combinations may relax differently.
The two seeds need not represent distinct phases.

Inspect `*_soft_minus.vasp`, `*_soft_plus.vasp`, optional
`*_soft_{minus,plus}_relaxed.vasp`, separate trajectories and
`*_soft_relax.dat` (total eV per distorted cell and maximum force in eV/Å).
The structures are available in `soft_structures`. Relaxation requires a live
potential. Check candidate stability independently before assigning a phase.

### Circular polarization and angular momentum

For a normalized mass-weighted mode and cyclic axes $(i,j,k)$ use

$$
p_{a\pm}=|e_{ai}\mp i e_{aj}|^2/2,\qquad
\mathbf l_a/\hbar=\mathrm{Im}(e_a^*\times e_a),\qquad
\chi_k=\sum_a(p_{a+}-p_{a-}).
$$

The time convention is $e^{-i\omega t}$. A normalized $(1,i,0)$ mode has
positive axial spin. The signed circular weight equals the axial component
per phonon in units of ℏ. It does not by itself determine crystal symmetry
or a thermal angular momentum. At zero or imaginary frequency use these
numbers only as eigenvector polarizations. Within a multiplet diagonalize
the axial rotation generator, sort by ascending eigenvalue and average
residual ties within $10^{-10}$. This basis can differ from the derivative
basis and the original band basis. Compare multiplet sums across analyses.

`*_polarization.npz` records q, frequencies, axis, atom and element labels,
and `sites` and `species` arrays indexed by q, mode, atom or element, then
$x,y,z,+,-,l_x,l_y,l_z$. The first three are squared Cartesian amplitudes.
The text file contains totals and χ. Python exposes `site_polarization`,
`species_polarization`, `angular_momentum` and `chirality`. Independent PDF
files use the common plot settings. See the paired numerical checks (local archive `benchmark/phase5a_20261213/README.md`).

## Fixed-cell MD spectra and temperature-dependent phonons

Run the [Ar example](../../examples/md_spectra/README.md) through the
existing `phonon` task. Omit both new inputs to leave the workflow disabled.

```ini
[phonon]
auto_relax = false
auto_kpath = false
supercell_matrix = [3, 3, 3]
spectrum_file = "trajectory.npz"
spectrum_qpoints = [0.3333333333333333, 0, 0, 0.3333333333333333, 0.3333333333333333, 0]
spectrum_half_window = 1.0
tdep_stride = 8
```

![Mode-resolved velocity spectra — Eigenvectors, MD velocities, Mode velocities, Kinetic SED, Spectral peaks](figures/phonon_6.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[Harmonic IFC2] --> B[Commensurate q eigenvectors]
    C[MD frames] --> D[Density correlation and dynamic structure factor]
    C --> E[Mass-weighted velocities]
    B --> F[Normal coordinates in velocity space]
    E --> F
    F --> G[Kinetic SED and peak fits]
    C --> H[Optional force regression]
    H --> I[Matched TDEP frequencies]
    B --> I
    I --> J[Temperature comparison]
    G --> J
```

</details>

### Inputs and scope

- Start with a fixed primitive structure. Use FD or an aligned harmonic
  `input_fc_file` and `ifc_supercell_file`. Keep the same masses and atomic
  ordering in the trajectory. Disable standardization and relaxation if they
  would change this reference. The spectrum workflow excludes fixed NAC.
- Supply `spectrum_qpoints` as consecutive reduced triples. Each must satisfy
  $M q\in\mathbb Z^3$ for the row supercell matrix $M$. Use the actual
  scattering vector, including the reciprocal offset of the desired zone.
  The dispersion plot uses the supplied order. No interpolation is applied.
- For one temperature, read a native CANVAS ExtXYZ with constant lattice,
  matching PBC, uniform `Time` in fs, `vel` in Å/fs or `velocity_unit="m/s"`,
  and optional `forces` in eV/Å. Set `temperature_k` explicitly (default 300).
- For multiple temperatures use a NumPy NPZ with real `positions` (Å),
  `velocities` (Å/fs) and optional `forces` (eV/Å), each shaped
  `(temperatures, frames, supercell atoms, 3)`. Include one `cell` (3×3 row
  lattice, Å), `elements` (Unicode strings), `temperatures` (strictly
  increasing labels in K) and scalar `timestep_fs` between saved frames.
  PBC follows the structure. Temperature labels are supplied by the user.
  Verify the measured kinetic temperature independently.
- Use stationary records without diffusion, site changes or center-of-mass
  drift. The site guard checks displacements against half the nearest
  distinct reference-site spacing. Check ordered atom identities separately.
  Prefer well equilibrated NVE production. Ensure the sampling Nyquist
  frequency exceeds the highest excitation. Aliasing cannot be undone.
- With forces, use the existing TDEP baseline correction and the same
  supercell order as `StructureBuilder.make_supercell`. Set `tdep_stride`
  (default 20 saved frames), `tdep_ridge_alpha` (default 0.0001) and
  `tdep_symmetrize` (default false). Retain at least two force snapshots.
  The stress-free ASR option is unsupported for this fit. No additional
  force evaluations are performed by the regression. Spectra use every frame.

### Conventions

For $L$ primitive translations and harmonic eigenvectors $e$ in the
cell-periodic gauge, the mass-weighted normal velocity is

$$
V_s(q,t)=\sum_{a,R}\sqrt{m_a/L}\ e_{as}^*(q)\cdot v_{Ra}(t)
 \exp(-i q_{\rm cart}\cdot R).
$$

Here $R$ excludes the basis position. Let $A_{s,k}$ be its forward DFT
divided by frame count $N$. With $\Delta f=1/(N\Delta t)$ in THz for a
sampling interval in ps, report kinetic energy per frequency

$$
P_s(f_k)=\frac{C}{2\Delta f}\sum_{j:\ |f_j|=f_k}|A_{s,j}|^2,\qquad
P=\sum_s P_s .
$$

$C=103.64269197$ converts amu (Å/fs)² to eV. DC and Nyquist enter once.
There is no taper or zero padding in this periodogram. The bin sum times
$\Delta f$ gives mean projected kinetic energy. Density scattering uses
a separate [two-sided estimator](../md/README.md#density-scattering).

Fit $b+A/[1+4(f-f_c)^2/w^2]$ in the harmonic frequency ±
`spectrum_half_window` (default 1 THz). Here $w$ is **full** width at
half maximum in cyclic THz. Under isolated exponential damping the energy
lifetime is $\tau_E=1/(2\pi w)$ ps, consistent with the
[projected SED convention](https://pysed.readthedocs.io/en/latest/theory.html).
Dephasing, thermostat effects and finite duration can bias this estimate.

![Temperature shifts — Compare MD peak frequencies and optional TDEP frequencies with the harmonic reference.](figures/phonon_6_tdep.svg)

Average spectral weight per state within harmonic groups separated by
at most $10^{-5}$ THz. Their MD fit is shared. TDEP branches are assigned
by global subspace overlap. Treat individual indices within a multiplet
as interchangeable. Inspect overlap before interpreting frequency changes.

### Reading the files

`*_spectra.dat` lists temperature, one-based q and mode indices, reduced q,
harmonic, TDEP and MD frequencies, overlap, FWHM, lifetime, fit quality
and status. `resolved` requires a single prominent peak (relative prominence
0.3), at least seven positive-frequency bins, an interior maximum, $R^2$
at least 0.8, center within one bin of the maximum, width at least two bins
and at least one width on each side. `unresolved` returns the peak bin.
`truncated` returns the fitted center. Both suppress linewidth and lifetime.
Other rejected peaks receive NaN. These filters cannot establish convergence.

`result.spectra` and `*_spectra.npz` store the table arrays, `q_fractional`,
`temperatures`, `velocity`, `mode_sed`, `sed`, `intermediate`, `dynamic`,
`lag_ps`, `frequency_thz` and `scattering_thz`. Spectral arrays follow
temperature, q, optional mode, then time or frequency. `harmonic_thz`
has no temperature axis. `tdep_rank` and `force_rmse` (eV/Å) are per
temperature. Missing forces or rank below $3N_{\rm atoms}-3$ leave
TDEP frequencies undefined. Inspect conditioning and force residuals even
when rank passes. Shared plotting settings control separate scattering,
SED and dispersion figures. Set `auto_plot=false` to skip plots.
See paired checks and limits (local archive `benchmark/phase5b_20261213/README.md`).

## Optical and coherent one-phonon spectra

From a copy of the [NaCl example](../../examples/phonon_response/optics/README.md)
run `canvas --run task.in`. Inspect `sample_optical.dat` for the Γ triplet
near 4.6164 THz and `sample_inelastic.dat` for resolved momentum transfers.
The supplied polarizability derivatives are a numerical exercise. Replace
them with physical derivatives before interpreting a Raman spectrum.

Infrared strengths use the zone-center modes and Born effective charges.

![Infrared strengths — Gamma modes, Born charges, Mode charges, IR strengths, Infrared lines](figures/phonon_7.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
  FC[Primitive cell and IFC2] --> E[Harmonic modes]
  E --> G[Analytic Gamma]
  Z[Born tensors] --> IR
  G --> IR[IR strengths]
  G --> R[Raman tensor and Stokes lines]
  D[Polarizability derivatives] --> R
  E --> U[Displacement tensors on the full mesh]
  U --> W[Debye-Waller factors]
  Q[Requested full momentum] --> W
  Q --> M[Modes at the requested momentum]
  FC --> M
  M --> A[Site amplitudes with phases and mass factors]
  W --> A
  A --> P[Coherent sum with neutron lengths or X-ray form factors]
  P --> S[Squared amplitudes with Stokes and frequency weights]
```

</details>

Each option is independent and disabled by default. Use a stable, periodic
3D crystal. Keep the reference orientation, atom order and masses fixed.
The optional fields in `[phonon]` are illustrated below.

```ini
calculate_ir = true
nac_born_file = BORN
raman_file = raman.dat
laser_wavelength_nm = 532
temperature_k = 300
scattering_qpoints = [1.12, 0.07, 0.03, 0.08, 1.16, 0.12]
qpoint_mesh = [3, 3, 3]
```

### Optical lines

Omit `nac_direction` for the analytic Γ limit. For mode $s$ use
$d_{as}=e_{as}/\sqrt{m_a}$, where $e$ is the unit eigenvector in
mass-weighted coordinates and $m_a$ is the mass in u. `calculate_ir` needs
one full Born tensor per atom and the electronic dielectric tensor in the
existing Wang BORN format. The solver subtracts the mean Born tensor.
The reported strength is $I_s=|\sum_a Z_a^* d_{as}|^2$ in $e^2/\mathrm{u}$.

Raman intensities use polarizability derivatives and the powder average.

![Raman response — Gamma modes, Polarizability, Raman tensors, Powder activity, Stokes lines](figures/phonon_7_raman.svg)

`raman_file` contains $3N$ rows in atom-major Cartesian x, y, z order.
Each row gives the nine row-major components of
$\partial\alpha/\partial u_{aj}$ in Å², with polarizability in Å³.
Use symmetric tensors with zero sum over atoms for each displacement axis.
For nonresonant powder scattering define

$$
R_s=\sum_{aj}d_{as,j}\frac{\partial\alpha}{\partial u_{aj}},\quad
a_s=\mathrm{Tr}(R_s)/3,\quad
A_s=45|a_s|^2+10.5\|R_s-a_s I\|_F^2 .
$$

The activity $A_s$ has units Å⁴/u. Relative Stokes weights are
$A_s(1-f_s/f_L)^4(n_s+1)/f_s$ for $0<f_s<f_L$, where
$f_L=299792.458/\lambda_{\rm nm}$ in THz and
$n_s=[\exp(hf_s/k_BT)-1]^{-1}$. The default laser wavelength is 532 nm
and the default temperature is 300 K. Optical weights for modes at or
below $10^{-4}$ THz are zero. Sum degenerate lines before comparing
calculations. These weights omit absolute instrument and optical factors.

### Momentum-resolved energy loss

![Coherent one-phonon scattering — Use mesh displacement tensors for Debye–Waller factors and solve modes at the requested momentum for coherent INS and IXS intensities.](figures/phonon_7_scattering.svg)

Use a flat sequence of full reduced momentum triples $H$, including the
reciprocal lattice vector. With reciprocal rows $B$ including $2\pi$,
$Q=HB$ in Å⁻¹. The Bravais-phase eigenvector uses the periodic dynamical
matrix. For $f_s>10^{-4}$ THz the coherent creation weight is

$$
S_s(Q)=\frac{n_s+1}{f_s}\left|\sum_a
\frac{b_a(Q)}{\sqrt{2m_a}} e^{2\pi i H\cdot r_a}
e^{-Q U_a Q^T/2} Q\cdot e_{as}^*\right|^2 .
$$

Here $r_a$ is fractional and $U_a$ is the harmonic displacement covariance
in Å² on the Γ-centered mesh. Converge the mesh for the Debye–Waller
factor. `periodictable` supplies real natural coherent lengths in fm for INS
and neutral atomic form factors in electrons for IXS. Compare reduced
weights within each probe. Incoherent, multiphonon and instrument effects
are excluded. See the [Phonopy convention](https://phonopy.github.io/phonopy/dynamic-structure-factor.html).

Python `result.response` and `*_response.npz` retain unbroadened weights
and the requested tensors or scattering factors. `*_optical.dat` and
`*_inelastic.dat` list one line per mode. Separate `*_ir.pdf`, `*_raman.pdf`,
`*_ins.pdf` and `*_ixs.pdf` use Gaussian standard deviation `smearing_width`
(default 0.035 THz). Set `auto_plot=false` to save data alone.
See validation and limits (local archive `benchmark/phase5c_20261213/README.md`).

### Resuming displacement calculations

With `resume_calc=True`, a matching checkpoint can restore completed
displacement pairs. PBC flags are compared element by element for both
tuple and array inputs. A different boundary mask, geometry, model or
displacement plan invalidates the restart.

## Supercell sensitivity

Sampled dynamical stability alone cannot determine the required IFC2 range.
Use a [supercell scan](../convergence/README.md#scientific-checks-in-native-scans)
at fixed displacement, primitive basis and q path to compare all frequencies.

### Interpreting a single spectrum

Inspect the [quality record](../io/README.md#reading-scientific-quality-checks)
for the IFC2 translation sum, signed frequencies and the physical DOS
integral. Missing DOS or unstable modes preclude a stable-crystal mode
count check. Vary displacement and supercell independently using the
[scan guide](../convergence/README.md#displacement-and-linewidth-sensitivity).

## VASP force calculations

[The Si example](../../examples/phonon_Si_vasp/README.md) uses a dedicated
supercell mesh and central displacements. Preserve `checkpoint.json` and
the VASP journal. Resume reconstructs raw IFCs from validated force pairs
before applying the acoustic sum rule. TDEP is outside this backend's scope.

## Symmetry diagnostics and rigid layer modes

The modes and irreps table lists the little co-group, number of Seitz
representatives, one-based members of each frequency cluster and its
dimensionless leakage. For a column basis $V$ of rank $d$ this is
$\max_g\|(I-VV^\dagger)U_gV\|_F/\sqrt d$. The classifier checks both
invariance and character multiplicities. Failure leaves the irrep unresolved.
The diagnostic states the cause. A composite label belongs to the subspace.
At a zone boundary the representation convention is printed with the result.
The silicon spring tests (external reference `src/tests/test_phonon_irreps.py`) cover both the
Gamma–X and Gamma–L directions and an inconsistent boundary splitting.

For a bilayer with the primitive sites ordered B, N, B, N, include Gamma
on the path and add **layer_ids = 1 1 2 2** in the PHONON section.
For a trilayer MoS2 ordered by sheet use **1 1 1 2 2 2 3 3 3**.
Layer identifiers must follow the actual primitive atom order. The first
two lattice rows span the layers. The first Gamma point produces
**layer_modes.npz** with frequencies in THz, multiplicities, labels, layer
masses (amu), normalized normal, per-layer weights and complex centroids.

For mass-weighted eigenvectors $e_i$, layer $L$ has displacement
$u_L=\sum_{i\in L}\sqrt{m_i}e_i/M_L$. Subtract the mass-weighted mean
translation $\bar u$. The relative weights are $M_L|u_L-\bar u|^2$.
The normal projection gives breathing and its in-plane complement gives
shear. Translation, breathing, shear and internal motion sum to unity.
The label requires a strict majority. A tie is mixed. Weights are averaged
over degenerate groups at 0.00001 THz tolerance. Only the raw centroids
depend on the chosen eigenvectors. Compare identical stackings at different
layer counts using their signed frequencies and projector weights.
Analytic fixtures (external reference `src/tests/test_layer_modes.py`) test the projection,
not a prediction of the materials' frequencies.

## Polarized lines and a polar sheet

Use **raman_derivatives(struct, potential, [.0025, .005], output_file="raman.dat")**
at zero applied field. The response must be electronic and clamped.
For each Cartesian displacement the routine differences either
$V(\epsilon_\infty-I)/(4\pi)$ in bulk or the open-cell polarizability
converted from e Å²/V to polarizability volume in Å³. All raw derivative
tables, transpose residuals and translation sums are retained. The smallest
step gives the exported 3N by 9 table in Å². No correction is made to hide
numerical drift. Inspect the residuals before passing this table to
**raman_file** or its **rows_a2** to **polarized_lines**. That function
reuses the phonon projection and validation. Pass matched incident and
analyzer unit vectors as rows for a rotation scan. IR uses incident
polarization only. The nonresonant Stokes occupation uses **temperature_k**.
Repeat with a separately recomputed solver and table at each strain.
Resolution is metadata in THz. No thermal shifts or linewidths are inferred.

For small in-plane Cartesian q (including 2π, in Å⁻¹) around Γ, use
**StrictPhononSolver(fc, nac=SheetNAC(born, screening_length_a, epsilon_top,
epsilon_bottom))** with two periodic axes. Following
[Sohier et al.](https://arxiv.org/abs/1612.07191), the rank-one correction
has prefactor $2\pi e^2 |q|/[A(\epsilon_\mathrm{env}+r_*|q|)]$ with
the average of the two surrounding permittivities, sheet area A and a
supplied isotropic intrinsic screening length. The correction vanishes
at Γ and is independent of the open-cell height. Use neutral effective
charges and short-range IFCs without a pre-existing macroscopic term.
This local expansion excludes the rest of the zone. See the
response tests (external reference `src/tests/test_sheet_spectra.py`).

### Separate two-step derivative estimate

If the underlying response is smooth and dominated by the quadratic
truncation error of central differences, explicitly call
**richardson_raman(result["scans"])** on two matched scans at h and 2h.
The estimate $(4D(h)-D(2h))/3$ is independent of any symmetry constraint.
Retain both raw tables, compare their residuals, and inspect the change
from the fine result. The estimate is subject to the original symmetry
and translation checks on projection. Two steps alone cannot quantify
the remaining higher-order error or establish model accuracy. See
the archived Si and AlN controls (external reference `src/tests/test_raman_archive.py`).

## Isolated-subspace geometry

**subspace_topology(frequency_thz, eigenvectors, bands,
gap_tolerance_thz=...)** expects a regular periodic two-dimensional mesh
without duplicated endpoints. Use the periodic cell convention, real
frequencies [Nx,Ny,modes] and mass-weighted complex eigenvector columns
[Nx,Ny,dof,modes]. The band list is zero-based. At each q the target
subspace must be separated from every excluded band. Singular neighbor
overlaps are rejected.

The unitary polar part of $U(q)^\dagger U(q+\delta)$ gives each link.
The plaquette follows +x,+y,−x,−y. Divide the returned phase by oriented
plaquette area for a local curvature estimate. The determinant phase
and Wilson eigenphases close in x. Check convergence of flux and minimum
overlap under mesh refinement. The total flux in units of 2π is left
unrounded. A sampled gap cannot rule out unsampled crossings.
Analytic and gauge checks (external reference `src/tests/test_centroid_topology.py`).

### Finite-displacement Raman response

In the phonon section, use `raman_steps = [0.0001, 0.0002]` on an insulating
reference cell with a zero-field electronic dielectric backend, or provide
`raman_file` for derivatives obtained separately. The finest signed central
difference of the polarizability volume (Å³) gives a derivative in Å².
The steps are examples, not convergence guarantees. All raw derivatives,
translation and symmetry residuals are stored in `raman_scans.npz` before
the existing validity gates. A failed derivative is never projected.

For parallel and crossed light use
`optical_polarizations = [1,0,0,1,0,0, 1,0,0,0,1,0]` and, optionally,
`optical_temperatures = [0,300]`. Each six values specify incident and
outgoing Cartesian unit vectors. In `response.npz`, polarized intensities
have axes temperature, positive Gamma multiplet and pair. Temperatures
change the Stokes occupation only. Run different fixed cells to compare
strain. The optional `optical_resolution_thz` sets the Gaussian FWHM on
the plotted optical lines and leaves the unbroadened archive unchanged.

### Long-wavelength polar monolayers

Specify **nac_sheet_file** with JSON fields **elements** in primitive order,
**born_e** as charge-neutral Cartesian tensors [atom,3,3],
**screening_length_a** in Å and positive relative **epsilon_top** and
**epsilon_bottom**. The analytic in-plane kernel scales as
2π |q| / (A (ε_env + r |q|)) with ε_env the two media's mean.
Use a short explicitly sampled in-plane path near Gamma. No bulk
screening, vacuum thickness or finite Gamma splitting is assumed.
The model does not establish dispersion at large wave vectors.

**gap_candidates** reports sampled adjacent gap closings, with zero-based
bands and mesh indices. **boundary_projection** uses one-based ordered
layer labels and a complete mass-weighted ribbon eigensystem to measure
left and right edge traces over entire degenerate multiplets. Neither a
small sampled gap nor a localized edge mode proves a topological charge.

For multiple strains, optical_series takes an explicit source and symmetric
strain matrix per independently computed Gamma spectrum. Supply mode_charge
and/or raman_tensor in the same Cartesian frame, polarization_pairs of
shape [pair, 2, 3], temperatures_k, laser_wavelength_nm and resolution_thz.
Grouped intensities are reported per sample and temperature. Signed input
frequencies remain available. The optional polarized plots are named
polarized_ir_N.pdf and polarized_raman_N.pdf, with one-based indices into
optical_temperatures and P1, P2, ... in input polarization order.

## Automatic FC2 planning

With `derivative_method = auto`, CANVAS first checks graph support. For
eligible float64 LJ and MACE calculations with symmetry enabled it computes
one energy graph and only independent Hessian products. The actual sampling
cell, species and periodic axes must support the mapping. The planner uses
signed permutations of Cartesian axes, a site tolerance no larger than
1e-10 Å and a condition number at most 10. If there is no saving it keeps
all home-site rows. Individual seeds may point along diagonals.

Set `displacement_symmetry = false` for a full Cartesian reference. An
explicit `autodiff` request still requires a differentiable backend. Neither
mode retries a failed graph as finite differences. Restart with the same
sampling plan. Full Cartesian AD checkpoints remain readable.


## Resolve candidate gaps and surface spectral weight

Use integer translation pairs with $D_{-R}=D_R^\dagger$ in the periodic cell gauge.
Supply the zero-based lower band and set a nonperiodic mesh direction to one. A
refined closing requires a separate invariant calculation before assigning a
topological charge.

For [surface_spectrum](../../examples/analysis_controls/surface_spectrum/task.json)
group the mass-weighted blocks into nearest principal layers. Use THz² and supply
either real matrices or objects with matching `real` and `imag` arrays. The retarded
spectral measure is per THz² at $f|f|$. A true `certified_bulk_gap` excludes bulk
modes by a band enclosure. False can also indicate insufficient normal sampling.
Surface excess alone does not imply a protected mode.

Run the [locate_nodes request](../../examples/analysis_controls/locate_nodes/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.

## CPU matrix assembly and integration

With a [CPU thread budget](../core/README.md#native-openmp-kernels),
large q blocks use independent rows for
$D_{ab}(q)=\sum_{s\mapsto b}\Phi_{as}\langle e^{i q\cdot R}\rangle/\sqrt{m_a m_b}$.
Here $R$ runs over equally short images in Å, $q$ is Cartesian in inverse Å
and the input IFC is in eV/Å². The original mass, Hermiticity and signed
frequency conventions apply. Partial tetrahedra compute their occupied
fractions, vertex moments and derivatives independently. Connectivity,
flat bands, projection and bin normalization retain the existing rules.
Tests compare equal IFCs with Phonopy and check integrated mode counts.
