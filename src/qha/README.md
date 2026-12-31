# Quasi-harmonic thermodynamics

Minimize vibrational plus static free energy over volume at each temperature.

## Quick start

From the repository root with CANVAS installed, use the [worked example](../../examples/qha_Al/README.md).
Keep the companion data files together. Check the model or training data paths
in [task.in](../../examples/qha_Al/task.in) before executing. Run in a fresh
copy of the example tree to preserve previous outputs.

```sh
cd examples/qha_Al
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result.json
```

The first command checks the request. The second performs the calculation.
Inspect status, data and artifacts in result.json. Output prefixes in the
deck resolve relative to its directory. Use a distinct prefix for each run.

## Other entry points

Use `canvas --run task.json` for JSON and `canvas --task qha --help`
for direct options. The following Python call uses the example directory.

```python
import json
from pathlib import Path

from canvas.cli import run_task

request = json.loads(Path("task.json").read_text())
request.pop("schema_version", None)
request["system"].pop("task_type")
result = run_task("qha", **request)
```

For MCP use the complete task.json request with validate_request followed by
execute_request in an authorized workspace covering all input and output paths.
See the [five entry points](../cli/README.md) for permissions and common flags.

## Method and interpretation

![Quasi-harmonic response — Volume grid, Static energy, Vibrational term, Free energy, Equilibrium](figures/qha.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A[Volume per grid point] --> B[Static energy of the fixed-volume cell]
    A --> C[IFC2 at this volume]
    C --> D[Phonon modes and vibrational free energy]
    B --> E[Combine contributions across the volume grid]
    D --> E
    E --> F[Minimize free energy plus pressure work at each temperature]
    F --> G[Equilibrium volume and thermal response]
```

</details>

$$
G(T,P)=\min_V[E(V)+F_{\rm vib}(V,T)+PV],\quad \alpha_V=V^{-1}(\partial V/\partial T)_P
$$

Read equilibrium volume in Å³ per cell and expansion in K⁻¹. The isotropic equivalent linear expansion is one third of the volumetric value.

Check imaginary modes, volume boundaries, q mesh, supercell and temperature step. Compare heat capacities using the same molar basis.

## Task parameters

| Parameter | Type | Schema default | Meaning and choices |
|---|---|---|---|
| `output_prefix` | str | `qha` | Prefix prepended to generated thermodynamic tables, reports, and PDF figures.  |
| `eos_model` | str | `bm3` | Analytical Equation of State (EOS) formulation used for F(V, T) inversion. bm3 / vinet / murnaghan / bm4 / poirier_tarantola |
| `pressures_gpa` | list | `[]` | Additional external pressures in GPa, with compression positive.  |
| `strain_range` | float | `0.06` | Isotropic volumetric strain amplitude (+/- 0.06 corresponds to +/- 6.0% volume sweep).  |
| `num_volumes` | int | `7` | Number of discrete volumetric strain knots sampled across the volume range.  |
| `relax_atoms` | bool | `True` | Relax internal atomic coordinates at each fixed unit cell volume.  |
| `force_tol` | float | `0.001` | Residual atomic force convergence threshold for clamped-cell relaxation (eV/Angstrom). [Active only when relax_atoms=True].  |
| `supercell_matrix` | list | `[2, 2, 2]` | Supercell dimension scaling vector [n1, n2, n3] for force constant evaluation.  |
| `qpoint_mesh` | list | `[16, 16, 16]` | Monkhorst-Pack q-point integration grid [q1, q2, q3] for phonon DOS evaluation.  |
| `temp_min` | float | `0.0` | Lower temperature boundary in Kelvin for thermodynamic integrations.  |
| `temp_max` | float | `1000.0` | Upper temperature boundary in Kelvin for thermodynamic integrations.  |
| `temp_step` | float | `10.0` | Temperature discretization increment Delta T in Kelvin.  |
| `output_report` | str | `None` | Custom destination path for the formatted ASCII QHA summary report.  |
| `output_plot` | str | `None` | Custom destination path for the multi-panel summary PDF/PNG diagram.  |
| `symmetry_prec` | float | `1e-05` | Symmetry distance tolerance in Angstrom.  |
| `mesh_symmetry` | bool | `False` | Use certified spatial q-mesh orbits; unsafe points use full solutions.  |
| `qpoint_shift` | list | `[0.0, 0.0, 0.0]` | Regular-grid offsets in grid-index units, each in [0, 1).  |
| `displacement_symmetry` | bool | `False` | Reduce central finite displacements using supercell symmetry.  |
| `finite_disp` | float | `0.01` | Finite displacement amplitude in Angstrom.  |
| `asr_type` | str | `simple` | Acoustic sum-rule enforcement scheme. none / simple / reciprocal |
| `hermitian_tol` | float | `0.005` | Dynamical-matrix Hermiticity tolerance.  |
| `smearing_method` | str | `tetrahedron` | Phonon DOS integration method.  |
| `smearing_width` | float | `0.035` | Phonon DOS broadening in THz.  |
| `ref_anchors` | dict | `None` | Optional experimental reference anchors for the report.  |

Shared controls are listed by `canvas --task qha --help`. Check the
resolved settings for conditional defaults. For supported plots use
[plot configuration](../io/PLOT_CONFIG.md) and inspect each exported artifact.
See the [method chapter](../../manual/tutorials/10_qha.md) and
regression references (local archive `benchmark/validation/README.md`) for validation scope.

### CPU workers in a volume sweep

Set `[execution] num_workers` above one or launch with multiple MPI ranks.
For finite differences with the built-in CPU LJ or standard MACE calculator,
the first N−1 volumes are independent. Each worker relaxes the internal
coordinates if requested, constructs FC2 and integrates the same phonon mesh.
One ordered writer publishes the checkpoints. The last volume keeps the
usual parallel displacement and phonon output path. The EOS fit consumes
all rows in volume order. Explicit hybrid `q_workers > 1` keeps parallelism
inside each volume. Use one worker and no MPI ranks for autodiff.

A fresh local sweep journals completed samples in
`<prefix>_qha_checkpoints/`. After success it keeps the last native
`checkpoint.json` and removes its own temporary journal. MPI and screening
retain per-volume files. Resume uses the original displacement identity at
each volume. Interrupted samples may repeat. Use a distinct output prefix
and directory for each new calculation.

### Automatic figures

Passing `auto_plot=False` to the engine suppresses its automatic figures
and keeps numerical exports. The convergence driver uses this setting
for individual trials. The default still generates figures. Explicit
plotting remains available.

## QHA in a Crystor screening run

The [ordered workflow](../workflow/README.md) isolates temporary relaxation
and phonon files in each candidate's QHA directory. Standalone paths are
unchanged. Inspect the full volume grid before increasing the temperature
limit. An out-of-range equilibrium or an unstable sampled volume invalidates
that run. Report an independently rerun narrower range separately.

## Volume coverage

The zero-pressure result includes `volume_window`. CANVAS drops both end
volumes and refits the remaining free energies using the same EOS. It
interpolates the stored cell heat capacities at the new equilibria. This
requires no additional force evaluations. Use at least three more volume
points than EOS parameters so the inner fit is overdetermined. An inner
fit failure leaves the main result intact and records insufficient evidence.

Inspect the largest absolute changes of αL and Cv across temperatures.
Recenter or widen the window if an equilibrium reaches a boundary.
For a separate [volume scan](../convergence/README.md#scientific-checks-in-native-scans),
change `strain_range` while holding the EOS and phonon settings fixed.

### Reading EOS and temperature sensitivity

At zero pressure the engine compares the sampled free energies using
the original EOS and an alternative fit on the same grid. The alternative
is Vinet for BM3 and BM3 otherwise. The separate volume-window check
removes one volume at each end. Both checks retain the original prediction.
Inspect `eos_sensitivity`, `volume_window` and the
[quality checks](../io/README.md#reading-scientific-quality-checks).
Use full-precision mol-cell values for heat-capacity and bulk-modulus
identities. Endpoint derivatives use one-sided information. The imposed
zero-temperature limit cannot show low-temperature convergence.

## Modal and anisotropic expansion

Pass a 3D QHAResult and mode arrays to **modal_expansion(result,
frequencies_thz, gruneisen, q_weights, bin_edges_thz)**. Use cyclic THz and
$\gamma=-d\ln\nu/d\ln V$ at the corresponding equilibrium volume.
Align modes first. Two-dimensional arrays are held constant across all
temperatures. Normalize q weights to one and use the same reference cell
for branches, volume and bulk modulus. Mark only explicitly identified zero
translations with **translation_mask**. Each signed contribution equals
$w_q\gamma C_v/(VB_T)$ in K⁻¹. Bins include their lower edge and the last
includes its upper edge. Compare the returned sum and residual with the
independent free energy minimum. Negative modes alone do not establish
negative expansion.

For **biaxial_expansion(symmetry, temperature_k, a0_a, c0_a, strain_a,
strain_c, free_energy_ev)** supply a complete constrained 3D tetragonal
or hexagonal free energy grid in eV/cell indexed by T, basal engineering
strain and axial engineering strain. Each local quadratic fit must have
positive curvature and an interior minimum. Inspect the fit RMS, strain
Hessian in eV, and the finite-difference residual between volume expansion
and twice the basal plus the axial coefficient. Use volume QHA under
cubic constraints. These calculations exclude 2D area expansion.
Worked harmonic and quadratic checks (external reference `src/tests/test_qha_expansion.py`).

For fixed-shape monolayers, use `sheet_expansion(T, areas_a2, F)`
with a sampled free energy F per sheet cell on a [T, area] grid.
The local quadratic fit returns an areal expansion in K⁻¹ and an
areal modulus in N/m. No thickness or vacuum enters. Cubic 3D cells
continue to use volume QHA. An interior convex minimum is mandatory.

## Harmonic derivatives

Set `derivative_method = auto` or `autodiff` in the QHA section to use
the corresponding phonon derivative policy independently at each volume.
Set `displacement_symmetry = true` to request eligible symmetry reduction.
The defaults remain `finite_difference` and no displacement reduction.
Volume sampling, free energy integration and fitting are unchanged.


## Fit the free energy on a common reference cell

Supply three or more increasing temperatures, a full-rank strain design, free
energies in eV per cell and heat capacities at fixed strain in eV per cell per K.
Columns use Green strains in engineering order `xx yy zz yz xz xy`. The minimum must
be inside the probes. The returned derivative is in this reference frame. With
$b=C_T d\eta/dT$, the adiabatic update is $C_S=C_T+T b b^T/(C_\eta/V_0)$. The moduli
are in GPa. This local quadratic fit does not generate free energies.

Run the [thermoelastic_tensor request](../../examples/analysis_controls/thermoelastic_tensor/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
