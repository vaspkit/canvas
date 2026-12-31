# Polarization changes in periodic systems

From [the BaTiO3 example](../../examples/polarization_BaTiO3/README.md), run
`canvas task.in` in the [field environment](../potentials/README.md#electric-fields)
or `canvas --run born.in` with native MACE and the supplied VASP response.
Check insulating character separately.

## Chain, sheet and bulk normalization

Try `canvas task.in` in the [Se chain](../../examples/polarization_Se)
or the [h-BN bilayer](../../examples/polarization_BN). Specify
`system.lattice_dim` as `1D`, `2D` or `3D`. POSCAR uses the first one, two or
three lattice rows. For nonstandard axes use explicit structure PBC in
Python or ExtXYZ. Keep the reference and target periodic axes identical.
Only periodic images enter the displacement mapping and neighbor list.

With field in V/Å and electric enthalpy in eV, the Cartesian cell dipole
$\boldsymbol\mu=-\partial\mathcal F/\partial\boldsymbol{\mathcal E}$ is in
$e\,\mathrm{Å}$. Use the actual periodic cell measure $M_d$ in Å$^d$.

$$
M_1=|\mathbf a|,\quad M_2=|\mathbf a\times\mathbf b|,\quad
M_3=|\det A|,\qquad
\Delta\mathbf P_d=\frac{e_{\rm SI}\,10^{10(d-1)}}{M_d}
(\boldsymbol\mu-\boldsymbol\mu^0).
$$

Here $e_{\rm SI}=1.602176634\times10^{-19}$ C. All three vector
components are retained. Use `canvas.polarization.normalize_dipole(struct,
dipole_e_a)` for an array of shape (..., 3). A fixed Born tensor gives
the linear estimate of the dipole change in the same units.

| Dimension | Measure | Cartesian change | Unit |
|---|---|---|---|
| Chain | `length_a` | `delta_p_c` | C |
| Sheet | `area_a2` | `delta_p_c_m`, `delta_p_pc_m` | C/m, pC/m |
| Bulk | `volume_a3` | `delta_p_c_m2` | C/m² |

For chains and sheets, direct `basic` and `verify` return cell dipoles
and clamped-ion `polarizability_e_a2_v` (e Å²/V). Its rows label dipole
components and columns label field components. The charge tensor is the
derivative of the cell dipole with respect to Cartesian displacement.
The low-dimensional verification differentiates the cell dipole directly.
Do not substitute the simulation box volume for a length or area.
`lattice`, `full`, automatic BORN export and ferroelectric mode paths
require bulk boundary conditions. Isolated molecules are outside this task.
See the sliding regression (local archive `benchmark/ferroelectricity/README.md`) for
replication, vacuum and independent energy-difference checks.

## Bulk convention

Provide `system.input_structure` and a commensurate `polar_reference`
(default `reference.vasp`) with the same lattice, atom mapping and origin.
At a common Cartesian electric field in V/Å, report the difference

$$
\Delta\mathbf P=\mathbf P(\mathbf R,\mathcal E)-\mathbf P(\mathbf R^0,\mathcal E),
\qquad 1\ e/\mathrm{Å}^2=16.02176634\ \mathrm{C/m^2}.
$$

The field model predicts the electric enthalpy. The negative first derivative
with respect to field divided by cell volume gives polarization. Its responses
use polarization as the first Cartesian index, with displacements in Å and
polarization in e/Å² for the Born derivative. The susceptibility below uses SI.

$$
Z^*_{i,\alpha\beta}=\Omega\,\partial P_\alpha/\partial R_{i\beta},
\qquad \epsilon^\infty_{\alpha\beta}=\delta_{\alpha\beta}
+\epsilon_0^{-1}\partial P_\alpha/\partial\mathcal E_\beta .
$$

The electronic dielectric tensor is dimensionless and clamped-ion. For mechanical models
provide `born_file` instead. Use the full [phonon BORN format](../phonon/nac.py)
with a conversion factor, a symmetric positive-definite electronic dielectric
tensor, and one row-major tensor per atom. The phonon reader subtracts the
mean charge tensor before contraction with nearest-image shifts.

$$
\Delta P_\alpha\simeq \Omega^{-1}\sum_{i\beta}
Z^*_{i,\alpha\beta}(\mathbf R^0)\Delta R_{i\beta}.
$$

## Results and limits

For 3D, `<output_prefix>_polarization.json` contains `delta_p_c_m2`, `volume_a3`,
`energy_ev`, `born_e` and `charge_sum_e`. In field mode it also contains
`field_v_a` and `dielectric_clamped`. Field tensors are evaluated at the
input structure. Linear-mode tensors come from the reference file, so their
projected sum is not an independent neutrality test. A mechanical potential
supplies the energy only. Avoid combining `born_file` with `mace_field`.

For Python use `canvas.run_polarization(struct, potential, params)`.
For MCP pass the same JSON to `execute_request` in an authorized workspace.
A polarization change is spontaneous only for appropriately chosen phases
and boundary conditions. For a Berry-phase reference follow a continuous
insulating path and unwrap its polarization quanta. The model dipole does not resolve Berry-phase branch choices in VASP data.

## Response modes

| response_mode | Calculation at the input structure |
| --- | --- |
| `basic` | Electronic response or linear displacement estimate |
| `verify` | Basic plus four central differences, using the native field model in float64 |
| `lattice` | Basic plus analytic Γ modes, directional Γ limit and ionic response |
| `full` | Both derivative and lattice calculations |

The same `polar_reference` and atom ordering are required in all modes.
Use `polar_displacement` in Å for displacements and `field_step` in V/Å for
field differences. The default steps are 0.001 and 0.0001, respectively.
The `verification.checks` arrays report the numerical derivatives and the
largest absolute component errors against autograd. Each atom is displaced
independently on all three axes. At fixed cell, with electric enthalpy
$\mathcal F$ and forces in eV/Å, the mixed derivatives must agree.

$$
P_\alpha=-\Omega^{-1}\frac{\partial\mathcal F}{\partial \mathcal E_\alpha},
\qquad
Z^*_{i,\alpha\beta}=\frac{\partial F_{i\beta}}{\partial \mathcal E_\alpha}
=\Omega\frac{\partial P_\alpha}{\partial R_{i\beta}}.
$$

Set `export_born = true` to write `<prefix>_BORN` for the phonon module.
The first line contains $k_e$ in eV Å per squared elementary charge.
The electronic tensor and one charge tensor per atom follow in row-major
Cartesian order. The exported charges have zero mean across atoms. Inspect
the raw `charge_sum_e` before using them. For supplied linear data, check
that the reference tensors remain representative of the input structure.

### Directional response and static permittivity

`lo_direction` is a nonzero reciprocal fractional vector. The default
`[0, 0, 1]` follows the third reciprocal basis vector. The phonon solver
rotates it into a Cartesian unit vector $\hat q$. At fixed strain the
analytic mass-weighted matrix receives the nonanalytic correction

$$
D^{\rm NA}_{i\beta,j\delta} =
\frac{4\pi k_e}{\Omega\sqrt{M_iM_j}}
\frac{(Z_i^{*T}\hat q)_\beta(Z_j^{*T}\hat q)_\delta}
{\hat q^T\epsilon^\infty\hat q}.
$$

The two spectra in THz are independently sorted. Identify the directional
partner by the squared eigenvector overlaps `nac_overlap_squared`. Sum
over degenerate subspaces when eigenvectors can rotate. For the relaxed
[ZnO cell](../../examples/polarization_ZnO), the seventh analytic branch
at 11.14 THz overlaps almost entirely with the eleventh directional branch
at 14.43 THz. Subtracting frequencies of equal rank would miss this splitting.

Let $e_s$ be a normalized analytic eigenvector, $M_i$ the mass in amu,
and $\lambda_s$ the eigenvalue in eV/(amu Å²) before frequency conversion.

$$
z_{s\alpha}=\sum_{i\beta} Z^*_{i,\alpha\beta}e_{s,i\beta}/\sqrt{M_i},
\quad \Delta\epsilon^{\rm ion}
=\frac{4\pi k_e}{\Omega}\sum_{s\in{\rm optical}}
\frac{z_s z_s^T}{\lambda_s},
\quad \epsilon^{\rm static}=\epsilon^\infty+\Delta\epsilon^{\rm ion}.
$$

The Γ calculation uses the input cell and central forces with reciprocal
ASR. The projections on mass-weighted translations identify the acoustic
subspace even when unstable modes precede it. `mode_charge_e_sqrt_amu`
uses e/√amu. `ir_strength_e2_amu` is the squared mode charge, without a
spectral linewidth or an absorption prefactor.

`static_status` records why a static result is withheld if any optical
frequency is at or below 0.0001 THz or the maximum force exceeds 0.001 eV/Å.
Static values apply at fixed strain, within the harmonic approximation.
Γ stability does not ensure stability elsewhere in the Brillouin zone.
At nonzero field, response is differential about the supplied bias and
zero-field symmetry labels are omitted.

Run `canvas --run full.json` in [BaTiO3](../../examples/polarization_BaTiO3)
or `canvas --run task.json` in [ZnO](../../examples/polarization_ZnO).
Use `canvas --template polarization --format ini` to inspect the controls.
The shared `PLOT.in` presets apply to separate polarization, diagonal
Born-charge, permittivity and frequency figures. Machine-readable results
retain all tensor components.

## Following an external bulk Berry branch

Supply a sequence of **total** Berry polarizations including the ionic
contribution in C/m², the corresponding lattice rows in Å, and a Boolean
insulating flag per state. Verify the electronic gap along the whole path.
See [ABINIT's polarization tutorial](https://docs.abinit.org/tutorial/polarization/)
for the electronic calculation and branch ambiguity.

~~~python
import numpy as np
from canvas.polarization import unwrap_berry_path
cells = np.repeat((4. * np.eye(3))[None], 3, axis=0)
out = unwrap_berry_path([[0, 0, 0], [0, 0, .1], [0, 0, .2]], cells, [True]*3)
print(out["delta_c_m2"][-1])
~~~

This illustrative path gives a change of 0.2 C/m² along z. For each state
$Q_i=eA_i/|\det A_i|$ (SI) and $r_i=P_i Q_i^{-1}$. The integer vector
**added_quanta** continues $r_i$ component by component from the first
state. **delta_c_m2** refers to the common first-cell basis $Q_0$.
**unwrapped_c_m2** is in each current cell. **raw_c_m2** is unchanged.
Maintain continuously corresponding axes and unchanged cell multiplicity.
A metallic or unknown state, a singular cell or a half-quantum tie stops
the analysis. Each true step must be below **max_step** (default 0.5)
in each reduced coordinate. Coarse data can alias a larger jump. Refine
the path to test this assumption. A field-model dipole cannot establish
the Berry branch. The oblique-cell test (external reference `src/tests/test_electric_paths.py`)
injects integer quanta and checks recovery independently.

## Dielectric and Born partitions

Call **dielectric_partition(lattice_response, explicit_modes=[4,5])** with
a stable Gamma record. The indices are an example. Use complete one-based
frequency groups (within 0.0001 THz) for the modes retained in a phase-field
model. An empty list keeps all ionic terms. Omitting the list leaves the
background undefined. The background adds only the other mode tensors to
the electronic tensor. Supply **sublattices** in atom order for new records
with site mode charges. For mode charge $Z=\sum_g Z_g$, allocate
$(Z_g Z^T+Z Z_g^T)/2$ times the same oscillator factor to group $g$.
This splits pair cross terms equally. Compare both sums separately with
the original ionic tensor. The result is a relative permittivity.

For an external fixed-cell Berry path, call
**born_path_contributions(positions_a, born_e, volume_a3, sublattices, berry)**.
Pass continuous unwrapped positions (steps, sites, xyz), effective charges
(steps, sites, polarization, displacement) and the matching **unwrap_berry_path**
record. Establish atom correspondence and an origin convention first.
The code sums $e Z^*_{a,ij}\Delta u_{a,j}/V$ with either the initial charges
or the mean of adjacent charges per segment. In C/m² the residual compares
each cumulative estimate with the Berry change since state zero. Review
the charge sum and mapping before interpreting individual site terms.
Tests (external reference `src/tests/test_response_partitions.py`) include changing charges and
a rotation of a doubly degenerate mode pair.

## Frequency response and infrared interface

Call **dielectric_spectrum(lattice_response, frequency_thz, damping_thz,
damping_source="assumed")** with stable zone-center data and positive cyclic
damping in THz, either one value or one per optical mode. For the convention
$\exp(-2\pi i f t)$, each ionic static tensor is multiplied by
$\nu^2/(\nu^2-f^2-i f\gamma)$. Positive damping gives lower-half-plane poles.
The constant electronic part is added once and the static sum checked.
No temperature correlations, optical interband dispersion or measured
linewidths are inferred.

Pass the result to **planar_optics(spectrum, exterior_relative, angle_deg)**
for one semi-infinite medium incident from a lossless dielectric.
Only a uniaxial surface normal to z or an isotropic medium is supported.
The p-polarized surface pole solves $\kappa_d/\epsilon_d+\kappa_m/\epsilon_x=0$.
Only forward decaying solutions beyond the exterior light line with a small
boundary residual are retained. Assumed damping yields comparison curves.

For electro-optic and photoelastic response use **optical_derivative** on
external optical tensors at a fixed positive frequency. Supply a common
source, crystal frame and clamped or relaxed boundary. Use symmetric
field perturbations in V/m along x,y,z or engineering strain in xx,yy,zz,
yz,xz,xy order. Both dielectric and inverse-dielectric slopes are returned
with perturbation axis first. See checks (external reference `src/tests/test_optical_response.py`).

## Curvature response

Use **curvature_response** for a specified bending series. Supply positive
curvature magnitudes (m⁻¹) and ordered minus/plus polarization and matching
homogeneous control arrays [sample,2,3]. A sheet uses C/m and returns C.
Bulk uses C/m² and returns C/m. Specify a reference plane, axis of the
strain gradient, thickness in m and electrical boundary. No division by
vacuum spacing is applied. Residual surface terms require independent
surface or thickness controls. The odd slope is an effective coefficient
along this geometry. See checks (external reference `src/tests/test_electric_extensions.py`).

For bulk flexoelectric inversion, pass independent strain gradients with
shape [sample, 6, 3] in 1/m, engineering order xx, yy, zz, yz, xz, xy, plus
paired polarization, homogeneous piezoelectric and surface controls (C/m²)
to flexoelectric_tensor. Preserve thickness and boundary conditions. A
training design lacking any of the 18 directions is rejected. For a 2D
bending series use curvature_response and report the sheet units separately.


## Fit a static nonlinear polarization branch

Supply a full-rank set of Cartesian fields in V/m including zero, and branch-aligned
polarization in C/m². With $P=P_0+\epsilon_0(\chi_1 E+\chi_2:EE)$, the symmetric
second response equals half the fitted Hessian divided by vacuum permittivity.
Optional electrostriction uses stress-free strains relative to the nonpolar
reference. Use `clamped` when strain is held fixed.

Run the [nonlinear_dielectric request](../../examples/analysis_controls/nonlinear_dielectric/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
