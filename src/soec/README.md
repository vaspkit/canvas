# SOEC — Second-order elastic constants

Calculate small-strain response from a reference cell and a potential. Bulk calculations return crystal stiffness and isotropic Hill estimates. Sheets and wires return in-plane and axial stiffness, respectively. Stable sheets and bulk cells also receive directional moduli and Christoffel phase speeds by default. Open the report for extrema and the `<prefix>_directional/` folder for plots and data.

## Quick start

Place the LAMMPS potential file `Al_zhou.eam.alloy` in the working directory or adjust its path. This FCC Al example uses a near-zero-pressure cell for this potential and disables both relaxation steps to compare the fits. Check residual stress and forces before using these settings for other materials.

```python
import numpy as np

from canvas import EAMPotential
from canvas.core.structure import Structure
from canvas.soec import SOECEngine, voigt_to_elastic_tensor

al = Structure(
    lattice=4.08165490 * np.eye(3),
    species=["Al"] * 4,
    coords=[[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]],
)
pot = EAMPotential("Al_zhou.eam.alloy")
for method in ("stress", "energy"):
    params = dict(
        soec_method=method, lattice_dim="3d", strain_range=0.0001,
        num_points=4, auto_relax=False, relax_atoms=False, output_prefix=method,
    )
    result = SOECEngine(al, pot, params).run()
    print(result.summary())
    if result.is_stable:
        print(result.mass_density, result.sound_velocity_average)
        print(result.debye_temperature, result.min_thermal_conductivity)
        c = voigt_to_elastic_tensor(result.stiffness_matrix)
        s = voigt_to_elastic_tensor(result.compliance_matrix, compliance=True)
```

Run `python -m canvas.soec --run task.in` or `python -m canvas.soec --run task.json`.
See the graphene examples in [INI](../../examples/soec_graphene/task.in)
and [JSON](../../examples/soec_graphene/task.json). Check the structure, potential and output paths first.
Use `generate_template("task.in")` to write a template and `resolve_soec_params(params)` to resolve settings and legacy aliases.
`SOEC_SPECS`, `DEFAULT_SOEC_PARAMS` and `SOEC_ALIASES` expose definitions, defaults and aliases. Legacy ELASTIC names remain available.

| Parameters | Defaults | Meaning |
|---|---|---|
| lattice_dim / periodic_axis | 3d / z | Choose 1d, 2d, 3d or auto. Specify periodic boundaries explicitly when possible. |
| soec_method | stress | Fit stress linearly or select energy for a quadratic fit. |
| strain_range / num_points | 0.01 / 4 | Maximum absolute strain and sample count. Symmetric pairs exclude zero. Odd counts round down to pairs, with at least one pair. Energy fits require two or more pairs. |
| auto_relax / relax_atoms | true / true | Relax the reference and the internal coordinates at each strain, respectively. Reference relaxation allows cell changes in 3D and only atomic displacements in lower dimensions. |
| force_tol / max_iters | 0.0001 / 200 | Force tolerance in eV/Å and iteration limit. Failed relaxation stops the calculation. |
| symmetry_prec | 0.0001 | Symmetry detection tolerance. Independent component counts are diagnostic. Sampling covers the full mode set. |
| temperature_k | 0 | Positive temperatures select the 3D thermal stress workflow. |
| thermal_npt_steps / thermal_nvt_steps | 2000 / 1500 | Steps for expansion and fixed-cell sampling per strain, respectively. |
| timestep_fs / discard_fraction | 1.0 / 0.3 | Time step in fs and initial fraction of samples discarded. |
| resume_calc / checkpoint_file | false / checkpoint.json | Resume matching static 2D or 3D calculations. Use separate directories for different tasks. |
| output_prefix | CANVAS | Output prefix. Static runs also accept output_report and output_plot for custom paths. |
| directional_analysis | true | Compute extrema, sections and directional data for stable sheets and crystals. Set false for the previous fit-only workflow. |
| section_plane | empty | Optional extra bulk Miller plane as a quoted string of three integers, e.g. `'1 1 0'`. Use indices in the supplied reference lattice. |

## Directional analysis in one calculation

![Directional elastic response — Project compliance along a loading direction or solve the Christoffel problem with density and a propagation direction.](figures/soec.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Directional moduli use compliance. Sound velocities also require a compatible mass density.
    A["Stable sheet or bulk stiffness tensor"] --> S["Invert stiffness"]
    B["Normalize the loading or propagation direction"] --> C
    S --> C["Contract compliance with the chosen directions"]
    C --> D["Evaluate directional moduli and Poisson ratios"]
    A --> E{"Compute sound speeds?"}
    B --> E
    E -->|No| F["Keep the elastic results"]
    E -->|Yes| G{"Positive areal or volume density supplied?"}
    G -->|No| H["Request density in matching SI units"]
    G -->|Yes| I["Diagonalize the Christoffel matrix"]
    I --> J{"All eigenvalues positive?"}
    J -->|No| K["Reject the acoustic solution"]
    J -->|Yes| L["Return speeds in m/s and mode polarizations"]
```

</details>

No new input is required. To add the (110) cut, add `section_plane = '1 1 0'`
to the existing `[soec]` block, or set `"section_plane": "1 1 0"` in the JSON
`soec` object. To keep numerical results without plots, set `auto_plot = false`
in `plot.in`. The same setting suppresses the static and thermal SOEC fit
figures. Internal MD runs have their own output settings.

For a stable 3D `result` from the quick start, inspect the returned data directly.

```python
a = result.directional
print(result.directional_extrema["young"])
n = a.crystal_direction([1, 1, 0])
m = a.crystal_direction([1, -1, 0])
print(a.evaluate(n, m)["poisson"])
print(a.evaluate(n)["shear_min_direction"])
speeds, polarizations, longitudinal_weights = a.christoffel(n)
print(speeds)
angles_deg, directions = a.section([1, 1, 0])
print(a.evaluate(directions)["young"])
```

To plot again with no potential or trajectory, read a saved tensor file.

```python
from canvas.soec import DirectionalElasticity

a = DirectionalElasticity.from_file("stress_soec_tensors.dat")
files = a.plot("review", plane=[1, 1, 0])
print(a.extrema(samples=4096)["shear"])
```

New files append `density_si` and `lattice_angstrom` comments after the
unchanged numeric blocks. For older files, pass `density_si=` in kg/m³ for
bulk or kg/m² for sheets and `lattice=` as a 3×3 row lattice if needed.
A plain symmetric 6×6 matrix in GPa or 3×3 in N/m also works via
`DirectionalElasticity(matrix, density_si=...)`. Without density the analyzer
returns static properties only. Use `a.export("review")` for tables only.
`result.directional_files` lists outputs written by the engine. Disabling the
automatic pass still permits explicit analysis of a stable result.

### Reading the plots and tables

- `xy.dat`, `xz.dat` and `yz.dat` contain 361 samples each including the
  repeated endpoint. In xy the angle runs from +x toward +y. The same rule
  applies to the other axis pairs. Sheets use only xy.
- For a Miller plane, `hkl_1_1_0.dat` is an example. With row lattice $A$,
  direct indices map to $uA$ and the plane normal is parallel to $A^{-1}h$
  for column $h$. Zero angle points along the projection of the Cartesian
  axis least aligned with the normal. The positive sense follows the right-hand
  rule about the normal. The first row records the actual starting direction.
- `surface.dat` samples 49 polar by 97 azimuthal angles. Columns include
  Cartesian directions, scalar values, transverse axes, polarizations and
  longitudinal weights. Headers identify units. Use the signed data for analysis.
- Each cut has separate plots for Young's modulus, linear compressibility,
  shear modulus, Poisson's ratio and sound speeds. Curves on a cut refer to
  loading or propagation directions in the plane. In bulk the transverse
  extrema explore the entire plane perpendicular to each loading direction.
  The second direction need not lie in the selected cut.
- The nine bulk surfaces show Young's modulus, compressibility, both envelopes
  for shear and Poisson's ratio, and the three speed branches. The radius is
  the magnitude. Color encodes the signed value. A corner triad indicates
  orientation without a surrounding box. PDF is the default. Shared plot
  settings control output format, resolution and color map. Dense angular
  curves omit legacy `~/.vaspkit` markers unless overridden in `plot.in`.
- A stable bulk run produces 24 directional PDFs by default, or 29 with an
  extra plane. Sheets produce five. Use separate prefixes when comparing runs.

### Directional elastic response

Use normalized Cartesian loading and transverse directions $n,m$ with
$n\cdot m=0$. Repeated Cartesian indices are summed over the active dimensions.
Let $A_{ij}=S_{ijkl}n_k n_l$ and $H_{ik}=S_{ijkl}n_j n_l$ for the full
compliance tensor defined below. Then

$$
E(n)=1/(n^T A n),\qquad \beta(n)=\operatorname{tr}A,\qquad
\nu(n,m)=-E(n)m^T A m,\qquad G(n,m)=1/(4m^T H m).
$$

Here $\beta$ measures linear response to hydrostatic compression or equibiaxial
in-plane pressure. Negative compressibility and negative Poisson ratios are
retained. For fixed $n$, project $A,H$ onto an orthonormal transverse basis.
The two eigenvalues give the exact transverse bounds after applying the
decreasing transformations above. The eigenvectors give the corresponding
$m$. In 2D the transverse space has only one dimension.

`evaluate(n)` accepts a single direction or a batch with the dimension last.
For 3D, `shear_min`, `shear_max`, `poisson_min` and `poisson_max` each have
a corresponding `_direction`. Supply `evaluate(n, m)` for specific `shear`
and `poisson` values. Use the latter names for sheets as well.
`extrema()` starts with the coordinate axes and 2048 circle or Fibonacci
hemisphere samples. Four separated seeds per bound are refined by tangent
steps halved down to $10^{-8}$ radians. These are numerical global estimates.
Increase `samples` and check convergence for strongly anisotropic materials.
Symmetry-equivalent and degenerate extrema do not have unique directions.

### Christoffel phase velocities

$$
\Gamma_{ik}=C_{ijkl}n_jn_l,\qquad \Gamma p_b=\rho v_b^2 p_b,
\qquad w_b=|p_b\cdot n|^2 .
$$

Use stiffness in Pa and mass per volume for bulk. For membranes use N/m and
$\rho_{2D}=\sum_i m_i/|\mathbf a\times\mathbf b|$ in kg/m². Only in-plane
modes are included. A flexural branch requires bending physics. The speeds
are phase speeds in m/s, distinct from group velocities and the Hill averages.
`v1` through `v3` are sorted by increasing speed at each direction, with
two branches in 2D. Polarization vectors are rows. A longitudinal weight
near one indicates nearly longitudinal motion. Branch character can exchange
at crossings. At degeneracy only the subspace and total longitudinal weight
within it are invariant. Finite-temperature predictions retain the isothermal
approximation of the fitted tensor.

## Methods and conventions

![Static stiffness — Reference cell, Small strains, Stiffness tensor, Stability](figures/soec_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Dimensionality determines the static elastic response and its units.
    A["Prepare the reference cell and allowed internal motions"] --> B{"Periodic dimensions"}
    B -->|One| C["Fit the axial response and report stiffness in nN"]
    B -->|Two or three| D{"Strain protocol"}
    D -->|Stress| E["Fit stress slopes for single Voigt modes"]
    D -->|Energy| F["Fit curvatures for single and paired modes"]
    E --> G["Symmetrize the stiffness matrix"]
    F --> G
    G --> H["Use in-plane stiffness in N/m or bulk stiffness in GPa"]
    H --> I{"Stiffness passes the eigenvalue check?"}
    I -->|No| J["Retain the fit and flag unavailable moduli"]
    I -->|Yes| K["Invert stiffness and compute elastic properties"]
```

</details>

### Strain, stress and fourth-rank tensors

The Voigt order is $(xx,yy,zz,yz,xz,xy)$ in 3D and $(xx,yy,xy)$ in 2D.
Engineering strain follows $\eta_I=d_I\epsilon_{ij}$ with $d_I=1$ for normal components and $d_I=2$ for shear.
Stress has no shear multiplier. With lattice vectors stored as rows, affine deformation follows $L'=L(I+\epsilon)$ at fixed fractional coordinates.
Use `voigt_to_strain_tensor`, `apply_affine_strain` and `stress_tensor_to_voigt`
for these operations. The last function symmetrizes stress and converts eV/Å³ to GPa.

- `get_stress_strain_modes()` supplies basis vectors. Fit each column using $\sigma_I(t)=b_I+C_{IJ}t$ over six modes in 3D or three in 2D.
- `get_energy_strain_modes()` supplies single and paired modes, 21 in 3D and six in 2D. Along $\eta=t u$, fit $\Delta U=a t^2+b t+c$. The curvature satisfies $K(u)=2a/V_0=u^T C u$, giving $C_{II}=K(e_I)$ and $C_{IJ}=[K(e_I+e_J)-C_{II}-C_{JJ}]/2$. One eV/Å³ equals 160.21766208 GPa.
- Symmetrize stiffness as $(C+C^T)/2$. For stable systems, engineering compliance is $S=C^{-1}$. With $I\leftrightarrow ij$ and $J\leftrightarrow kl$, the tensor components are $C_{ijkl}=C_{IJ}$ and $S_{ijkl}=S_{IJ}/(d_I d_J)$. In particular, $S_{xyxy}=S_{66}/4$.
- `voigt_to_elastic_tensor(matrix, compliance=False)` and `elastic_tensor_to_voigt(tensor, compliance=False)` preserve units in 2D and 3D. Pass `compliance=True` in both directions for compliance. Inputs must be finite. Matrices must be symmetric and tensors must satisfy minor and major symmetry.
- `canvas.soec.symmetry` exposes `CrystalSOECSymmetry` for independent components and `compute_bond_matrix` for rotations. Use `soec_matrix_to_vector` and `soec_vector_to_matrix_6x6` to extract and populate entries by key.

### Bulk moduli and empirical indicators

The smallest 3D stiffness eigenvalue must exceed $10^{-4}$ GPa. This threshold assumes near-zero external stress. Assess prestressed stability and phonon stability separately. Failed checks retain stiffness, eigenvalues and fit data. Compliance and derived moduli become NaN. Sound speeds and hardness estimates are unavailable.

Define $D_X=X_{11}+X_{22}+X_{33}$, $O_X=X_{12}+X_{13}+X_{23}$ and
$H_X=X_{44}+X_{55}+X_{66}$. The Voigt, Reuss and Hill moduli follow.

$$
B_V=(D_C+2O_C)/9,\quad G_V=(D_C-O_C+3H_C)/15,
$$
$$
B_R=1/(D_S+2O_S),\quad G_R=15/(4D_S-4O_S+3H_S),
$$
$$
B=(B_V+B_R)/2,\quad G=(G_V+G_R)/2.
$$

`bulk_modulus_vrh` and `shear_modulus_vrh` store values in V, R, H order.
Young's modulus is $E=9BG/(3B+G)$ and Poisson's ratio is $\nu=(3B-2G)/[2(3B+G)]$.
The universal anisotropy index is $A_U=5G_V/G_R+B_V/B_R-6$ and mean Cauchy pressure is $P_C=(O_C-H_C)/3$.

The empirical ductility vote requires at least two of $B/G>1.75$, $G/B<0.571$, $\nu>0.260$ and $P_C>0$. These correlated indicators cannot replace fracture tests.
The Chen, Tian and Teter hardness estimates in GPa are clipped at zero and given respectively by
$2(G^3/B^2)^{0.585}-3$, $0.92(G/B)^{1.137}G^{0.708}$ and $0.1769G-2.899$.

### Sound speeds and thermal estimates

Use the volume $V$ of the static reference cell or mean NPT lattice, with atom count $N$ and atomic masses $m_i$ from the same cell.
In SI units, $\rho=\sum_i m_i/V$ and $n=N/V$. Use moduli in Pa and density in kg/m³.

$$
v_l=\sqrt{(B+4G/3)/\rho},\quad v_t=\sqrt{G/\rho},\quad
v_m=\left[(v_l^{-3}+2v_t^{-3})/3\right]^{-1/3}.
$$
$$
\Theta_D=\frac{\hbar}{k_B}(6\pi^2 n)^{1/3}v_m,\qquad
\kappa_{\min}=\tfrac12(\pi/6)^{1/3} k_B n^{2/3}(v_l+2v_t).
$$

The acoustic Grüneisen estimate is $\gamma=3(1+\nu)/[2(2-3\nu)]$.
`mass_density` uses g/cm³ and `cell_volume` uses Å³.
`sound_velocity_longitudinal`, `sound_velocity_transverse` and `sound_velocity_average` use m/s.
`debye_temperature` uses K and `min_thermal_conductivity` uses W/(m·K).
The Cahill–Pohl high-temperature estimate does not predict the actual conductivity. To update a result manually, call
`result.compute_acoustic_and_thermal(density_g_cm3, cell_volume_ang3, num_atoms)` with consistent values for one cell.

Run `SOECEngine(al, pot, {"temperature_k": 300}).run()` or
`ThermalSOECEngine(al, pot, temperature_k=300).run()` for finite temperatures.
Average the retained lattice matrices after zero-pressure NPT equilibration, strain that cell and fit mean NVT potential stress linearly. The isothermal estimates omit kinetic stress and adiabatic corrections. Check convergence with supercell size, strain window, equilibration and sampling duration.

### Sheets and wires

For sheets, the first two lattice vectors must lie in the periodic xy plane. The third vector may have an in-plane component.
The normal height $h=V/|\mathbf a\times\mathbf b|$ in Å retains the field name `c_vac_length`.
With $I=(1,2,6)$, the in-plane stiffness is $C^{2D}=0.1h C^{3D}_{I,I}$ in N/m.
Recompute volume-based stress or energy curvature for each vacuum spacing.

The full in-plane matrix includes $C_{16},C_{26}$. Its smallest eigenvalue must exceed $3\epsilon_{\rm machine}\max_i|\lambda_i|$.
Use `stiffness_2d` and `compliance_2d` for the in-plane components below.

$$
E_x=1/S_{11},\quad E_y=1/S_{22},\quad G_{xy}=1/S_{66},\quad
\nu_{xy}=-S_{12}/S_{11},\quad \nu_{yx}=-S_{12}/S_{22}.
$$

The equibiaxial area modulus is $(C_{11}+C_{22}+2C_{12})/4$.
At fixed shear strain, $M_x=C_{11}-C_{12}^2/C_{22}$ and $M_y=C_{22}-C_{12}^2/C_{11}$.
With shear coupling, $M_x,M_y$ differ from the free uniaxial moduli.

For a wire along its periodic axis, use reference length $L_0$, cross section $A=V/L_0$ and tension $F=0.01\sigma A$ with stress in GPa, area in Å² and force in nN.
Axial stiffness is $dF/d\epsilon$ or $U''(0)/L_0$. One eV/Å equals 1.602176634 nN.
Axial stability requires stiffness above $10^{-6}$ nN. Failed checks suppress finite positive compliance.
The radial Poisson ratio is the negative slope of relative mean radius against axial strain. Radius is the mean distance to the transverse centroid. The zero fallback for a vanishing initial radius has no physical interpretation. Neither sheets nor wires receive bulk sound speeds.

## Outputs and verification

- `SOECResult.summary()` returns text. `save_txt()` writes the report and compliance. `save_dat()` exports matrices or axial stiffness. Default suffixes are `_soec_report.txt` and `_soec_tensors.dat`. Thermal runs include temperature in the prefix.
- `result.plot()`, `plot_soec(result)`, `plot_soec_fits(result)` and `SOECPlotter(result).plot_fits()` export component fits using shared plot settings and the default base suffix `_soec_fits`.
- `raw_curve_data` stores strain, response, fit and units. For residuals $r=y-\hat y$, `fit_metrics` reports $R^2=1-\sum r^2/\sum(y-\bar y)^2$, $\sqrt{\langle r^2\rangle}$, maximum absolute residual and intercept. When the total sum of squares is at most $10^{-14}$, the convention is $R^2=1$. Inspect absolute residuals too.
- With the current source installed, run `python -m unittest discover -s src/tests -p 'test_soec_properties.py'` from the repository root. The isotropic case uses Lamé parameters of 40 and 30 GPa and expects $B=60$, $G=30$ and $A_U=0$. Tests also cover rotation invariance of elastic energy, shear factors, stability and reference cells.
- For the FCC Al example, the stress fit gave $C_{11}=127.0951$, $C_{12}=81.3546$ and $C_{44}=36.4307$ GPa. The maximum absolute stiffness difference between fits was about $2.34\times10^{-5}$ GPa. This checks consistency for one potential. Experimental accuracy remains untested.


### Directional verification

Run `python -m unittest discover -s src/tests -p 'test_soec*.py'` with the
current package installed. Analytic checks cover isotropic bulk and membrane
limits, cubic acoustic axes, signed properties, transverse extrema, oblique
planes and rendering. The external benchmark (local archive `benchmark/soec_directional/README.md`)
compares 64 frames per system for Al, Cu, diamond, Si, graphene and h-BN.
Only Al and Cu compare independent stiffness extraction with the same potentials.
The other four cases test postprocessing of externally supplied stiffness.

## Isothermal response at finite temperature

```ini
[soec]
thermal_temperatures = [100.0, 300.0]
thermal_method = fluctuation
thermal_npt_steps = 2000
thermal_nvt_steps = 1500
thermal_sample_interval = 10
thermal_seed = 617
discard_fraction = 0.3
strain_range = 0.001
```

![Isothermal stiffness — Choose strained NVT regression or the tangent, covariance and kinetic estimator.](figures/soec_3.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A[One temperature or series] --> B[Optional isotropic NPT cell average]
    B --> M{Thermal method}
    M -->|Stress regression| C[NVT at positive and negative strains]
    M -->|Fluctuation| D[Mean affine tangent minus scaled stress covariance plus kinetic term]
    C --> E[Symmetric isothermal tensor]
    D --> E
```

</details>

Use an unconstrained 3D supercell with at least two atoms. Zero NPT steps
keeps the supplied cell. A series takes precedence over `temperature_k`.
The last SOECResult is returned, with all tensors in `*_thermal.json`.
Use `thermal_method = stress_strain` for the default signed regression
of the mean tensile stress including kinetic pressure against engineering
strain. Identical seeds across paired strains reduce sampling noise.

For `fluctuation` the fixed-fractional-coordinate Cauchy tangent is
$C_{ij}=\langle\partial_j\sigma_i^U\rangle
-V\,\mathrm{cov}(\sigma_i^U,\sigma_j^U)/(k_BT)
+(N-1)k_BT\,d_i d_j/V$, where $d=(1,1,1,0,0,0)$.
The last term accounts for fixed center-of-mass momentum. Use consistent
energy-density units. Each retained frame uses central affine differences
for six strain directions. `*_response.json` records terms in GPa before
symmetrizing the tangent. Interpret near zero prestress. This convention
differs from a pure energy Hessian at finite stress. Check cell size,
residual stress, strain amplitude and trajectory correlation independently.
`examples/research/thermal.py OUTPUT` checks the response by direct
Boltzmann reweighting. Its short runs cannot establish material trends.

### LAMMPS replay of thermal elastic tensors

From the repository root, use a Python environment with CANVAS, NumPy
and the LAMMPS Python package including the Al and Cu Zhou alloy tables.

```sh
OMP_NUM_THREADS=1 python examples/research/thermal_lammps.py OUTPUT
```

Open `OUTPUT/Al_fluctuation.json` for both 6×6 tensors in GPa and the
maximum absolute difference. The other files cover Cu and stress regression.
The script checks all components against a 0.0001 GPa absolute tolerance.
It uses four shared frames per strain to isolate the estimators.
See the 300 K replay (local archive `benchmark/thermal_soec_20261213/README.md`)
for reweighting, pressure conventions and sampling limits.

## Finite-temperature sampling diagnostics

With either `thermal_method = "stress_strain"` or `"fluctuation"`, inspect
`*_sampling.json` or `result.sampling_statistics`. After discarding the
initial fraction, the engine refits four contiguous blocks when at least 16
samples remain. Each component has an approximate 95% half-width
$t_{0.975,3}s_{block}/2$ in GPa. The full record supplies the point estimate.

Positive adjacent pairs of normalized stress autocorrelations estimate
$N_{eff}=N/\max(1,1+2\sum_{k>0}\rho_k)$. The minimum across fluctuating
channels and states must reach 16. Inspect early-to-late change, block bias
and the lowest stiffness eigenvalue. For NPT expansion the four retained
block volume means must span at most 1% of the mean with at least 16 frames.
A null NPT flag means expansion was skipped. A candidate still needs
duration, size and strain checks. A temperature series returns the last
result and saves diagnostics for each temperature.

### Interpreting the stability screen

The [quality record](../io/README.md#reading-scientific-quality-checks)
uses the stiffness in the active strain space. Its minimum eigenvalue
has units of GPa in bulk, N/m in a plane and nN for an axial response.
Inspect residuals and repeat the strain-window fit separately. Positive
definiteness alone cannot establish fitting accuracy or stability under
an arbitrary external load.

## Reviewing saved evidence

Import `diagnostic` from `canvas.io.result_diagnostics`. Additional
evidence belongs in the offline field mapping. It adds no input keywords.

Use `diagnostic("soec", vars(result))` to inspect paired strains and
the change of the fitted slope (stress) or quadratic coefficient (energy)
after trimming both extremes. Coefficients retain their response units.
Provide `strain_rotations_cartesian` and `point_group_limit` for the 3D test
$K^T C K=C$, where $K$ acts on engineering strains. A reference tensor
requires `shear_convention="engineering"`, `matching_units=True` and a
separate `tensor_limit`. Keep GPa, N/m and nN results distinct.

## Internal relaxation contribution

In Python call `canvas.soec.response.internal_relaxation(C_fixed, C_free,
clamped_path=first, relaxed_path=second)`. Each path is a mapping with
`reference`, `strain_measure`, `strains`, `residual_stress`, `constraints`
and `unit` identifying the common protocol apart from internal relaxation.
Use GPa for 6×6 bulk or N/m for 3×3 sheet engineering stiffness.

The returned internal change is $C_{free}-C_{fixed}$. Optionally pass the
positive internal energy-density Hessian `force_constants` and its mixed
strain derivatives `coupling` in the same coordinate basis. Remove constrained
and translational modes first. The reconstruction
$C_{fixed}-G^T K^{-1}G$ reports the residual against $C_{free}$.
Degenerate modes are grouped before ranking by Frobenius norm. See
the analytic two-mode case (external reference `src/tests/test_roadmap_mechanics.py`).

### Fixed pressure

`canvas.soec.response.pressure_stability(c, pressure_gpa=15.)` expects
the Green-strain energy Hessian per current volume in engineering Voigt
order at the loaded reference. Positive pressure denotes compression.
This returns the enthalpy Hessian, Kelvin eigenvalues and the softest strain.
Use hydrostatic boundary conditions only.

### Rotated aggregates

Use `canvas.soec.response.texture_average(c, rotations, weights)` with
proper crystal-to-specimen rotations and nonnegative grain weights.
Read Voigt, Reuss and Hill stiffness in GPa. The pole vectors use the
crystal 001 and specimen z directions, without angular smoothing or
point-group folding.

## Independent static strains

Use `[execution]` with `num_workers = 2` to sample independent strains on
two CPU workers. Use `derivative_method = finite_difference`. For clamped
ions set `relax_atoms = false` and optionally `inference_batch = 2` on a
stress-capable batch calculator. With relaxed ions leave the batch size at
one. A single reference cell precedes every mode. The parent restores
cached sample IDs, converts Cauchy stresses and fits the full curves in
the original order. Thermal and automatic-differentiation runs are serial.
