# Static piezoelectricity

From the checkout, place the trusted MACEField-MH-1 checkpoint in `models/`,
install its MACE-Field runtime, and run the four-atom bulk example.

```bash
cd examples/piezoelectricity_ZnO
canvas task.in
```

Read `zno_piezoelectricity.json` first. Check `status`, reference stress and
forces, the measured columns in `differences` and `diagnostics` before using
`e_relaxed_proper` or `d_pc_n`. The example also requests a harmonic dielectric
calculation and six independent field relaxations. For a quicker first run use
[Si](../../examples/piezoelectricity_Si) or [a sheet](../../examples/piezoelectricity_MoS2).
Run `canvas --describe piezoelectricity` or generate a complete template with
`canvas --template piezoelectricity --format json --output sample.json`.

## What the slopes mean

A is a row lattice. F satisfies A = A0 Fᵀ. The strain columns are xx, yy, zz,
2yz, 2xz and 2xy. The polar index comes first. Tensile stress is positive and
its shear entries have no factor of two. Each signed strain starts at the same
zero-field structure. The clamped calculation preserves fractional positions.
The relaxed calculation minimizes internal coordinates at the imposed lattice.

For the Cartesian polarization density P, the improper derivative uses P,
and the proper derivative uses det(F) F⁻¹ P. Both are stored. A rigidly
transported dipole gives zero proper response. `proper_piezo` selects the
primary `e` field and the curve. Derived quantities use the proper derivative.
Subtract the clamped tensor from the relaxed tensor to obtain the internal
contribution. A second evaluation contracts unprojected Z*[atom,P,position]
with the slope of unwrapped internal shifts, after removing translation.
The acoustic sum and the component differences are reported separately.

`strain_points = 5` uses ±a, ±a/2 with a shared zero. The inner pair gives
the displayed slope. The outer slope measures step sensitivity. Three points
give a single central difference and cannot diagnose step convergence. A
five-point guard flags non-affine offsets above 0.02 Å that exceed half the
inner shift when extrapolated to zero. Inspect the original signed points.
This heuristic does not establish phase continuity. The backend supplies
single-valued field derivatives, with no Berry-phase unwrapping.

Full sampling is the default. `symmetry_reduce` uses space or layer operations
of the relaxed reference to span engineering strain space. Polar response
transforms as a Cartesian vector. Stress transforms by the inverse transpose
of the strain map. `measured` only contains the directions listed in `sampled`.
`projected` is the symmetry fit. Always inspect forbidden components before
projection and compare with full sampling for a new material.

## Electrical and mechanical boundaries

The zero-field stress derivative gives C in GPa. Its symmetric part gives
S in GPa⁻¹. For bulk, d = 1000 e S in pC/N. Positive eigenvalues and a
condition number at most 10¹⁰ are required for inversion. A failed inversion
leaves the sampled response intact. A discontinuous internal shift also
withholds the linear relaxed tensor. If only clamped ions are requested,
the stress, compliance and d use that same constraint.

`calculate_converse` relaxes ±E0 at zero stress, starting separately from the
reference. E0 = FᵀE is fixed. The stress correction is sym(E ⊗ P) using the
current cell dipole per simulation volume. The central Green strain slope
is in pm/V. The field models share immutable weights. Small-signal solves
require force and cell tolerances no larger than 10⁻⁷ eV/Å and 5 × 10⁻⁶ GPa
(or N/m), respectively. A stalled near-equilibrium step may receive up to
three bounded force/stress corrections within the step budget. The original
limits are checked again. The first stop is recorded when this occurs.

`calculate_dielectric` uses the fixed-strain electronic plus ionic static
permittivity from the Gamma force constants. A nonpositive optical mode
prevents this step. Using SI units and absolute permittivity,

- εσ = εη + e S eᵀ
- g = (εσ)⁻¹ d in V m/N and h = (εη)⁻¹ e in V/m
- k² for a specified i,J equals dᵢⱼ² / (εσᵢᵢ Sⱼⱼ) without summation.
- Principal couplings are singular values of (εσ)⁻¹ᐟ² d S⁻¹ᐟ².

The directional value is pᵢ dᵢⱼₖ nⱼ nₖ for unit stress axis n. Each physical
shear entry splits equally between jk and kj. The default probe is n.
Use `measurement_axis` for a fixed probe, `load_axis` for an additional
projection and `angular_step` to refine the grid. The directional surface
uses absolute radius and signed color. Extrema are numerical search results,
with their axes, symmetry images and change from the sampled extrema.

## Two dimensions and outputs

For a sheet use two periodic directions and align the surface normal with
the nonperiodic Cartesian axis. For xy only xx, yy and xy are loaded.
The polarization has three Cartesian components including the normal dipole
per area. The area ratio replaces the volume ratio. The box stress times
volume/area gives intrinsic sheet stiffness in N/m after unit conversion.
The reported e has units C/m, and d = 10¹² e S in pC/N. No effective
thickness is assumed. Bulk dielectric g, h and k are disabled.

The reference POSCAR and the `structure` workflow port identify the reference
cell. The JSON stores PBC and all Cartesian point structures at full precision.
The samples table contains both densities and stress. The directions table
contains angles in degrees, n and signed d. The Gamma checkpoint is separate.
Each PDF shows one property. Circles are observations and lines show the
central derivative of the largest responding component per imposed direction.
For a flagged discontinuity the plots omit the line. Set `auto_plot = false`
in `PLOT.in` to skip rendering. Replot from a saved JSON without loading a model.

```python
import json
from pathlib import Path
from canvas.io.plot_config import load_plot_config
from canvas.piezoelectricity.plotter import plot_response

result = json.loads(Path("zno_piezoelectricity.json").read_text())
plot_response(result, "review", load_plot_config())
```

Definitions follow the [proper polarization derivative](https://arxiv.org/abs/cond-mat/9903137)
and [coupled response tensors](https://arxiv.org/abs/cond-mat/0501548).
Check the insulating phase, domain, formation of a stable minimum, model
transferability, strain and field amplitudes and ionic tolerances separately.

If `status` is `partial`, check both `reason` and `dielectric_status`.
An invalid permittivity or a soft optical mode prevents use of g, h and k.
The separately computed stable mechanical and direct response is retained.
The regression report (local archive `benchmark/validation_runs/p12-p13-2lMA0th4/REPORT.md`)
also shows how a discontinuous internal shift invalidates a relaxed tensor.

## Read a VASP piezoelectric response

```python
from canvas.piezoelectricity import read_vasp_piezoelectricity

response = read_vasp_piezoelectricity("OUTCAR")
print(response["version"], response["status"], response["e0_raw"])
if response["e0"] is not None:
    print(response["e0"], response["e"])
```

Supply the original OUTCAR of a single completed response calculation.
The signed tensors have shape (3, 6), in C/m², ordered xx, yy, zz, yz,
xz, xy. Multiply by the cell height in meters for an isolated in-plane
sheet response in C/m. Check electronic convergence separately.

For [VASP issue 119](https://vasp.at/wiki/Known_issues), the reader
reconstructs the point-group average of the directional terms in e Å,
checks the total against the printed tensor and subtracts twice the signed
PAW term from the clamped response. It leaves the file and ionic term
unchanged. Raw values are `e0_raw` and `e_raw`. The latter and the relaxed
`e` require an ionic block. `paw`, `applied` and `status` document the action.
Always start from the OUTCAR. Never subtract a second time.

Auto mode covers stock 5.x through 6.6.1 within the supported nonmagnetic
OUTCAR format. A final block already corrected relative to the directional
blocks is recognized. A locally patched binary may retain the same version
and change both blocks. Pass `paw119="patched"` for that build. Unknown
versions require explicit confirmation with `"affected"` or `"patched"`.
Missing PAW blocks, as seen in finite-field runs, give `missing_paw` and no
corrected value. Inconsistent directional totals raise an error.
Berry finite differences, Born charges and dielectric tensors are independent
of this postprocessing step.

## Checking two field steps against two strain steps

Use **calculate_converse = true**, **verify_response = true** and
**strain_points = 5** to compare the central pairs at half and full
**strain_amplitude** and **field_step**. Each pair starts from the same
zero-field reference. The legacy converse field remains the outer step.
Read **field_scans** in the JSON result for the two sets of signed field
states, the zero-stress strain slope (pm/V) and the matched direct d
(pC/N). Compare the ionic proper response from relaxed minus clamped
polarization with the product of $Z^*=\partial F/\partial E$ at fixed ions
and the measured internal strain derivative. The force estimate and the
polarization estimate are reported separately.

Under **diagnostics.point_group** the projector averages $R e T^{-1}$
over point-group rotations $R$ and their engineering-strain actions $T$.
Zero rows require forbidden components to vanish. Equal and opposite rows
identify signed equivalences. Inspect residuals in the e units. Only
measured columns are checked. Turn off symmetry reduction for full checks.

The direct stiffness uses fixed E. A stable bulk static dielectric calculation
also returns **stiffness_fixed_d_gpa**, obtained from
$C^D=C^E+e^T(\epsilon^\eta)^{-1}e$ in SI before conversion to GPa.
This is a constitutive transformation. The field scan holds reduced field
fixed and never imposes a fixed-D trajectory.
Use **canvas.piezoelectricity.response_columns(result, "OUTCAR")** to keep
the original VASP terms, issue 119 status, any corrected values and the
two independent derivative estimates in separate fields. Verify phase,
frame and constraints before comparing different models or calculations.
See small-system checks (external reference `src/tests/test_piezo_verification.py`).

## Internal relaxation contributions

For bulk dielectric runs with clamped and relaxed strain samples,
**internal_partition** uses the measured columns of the inner strain pair.
With $D=\partial u/\partial\eta$ in Å, the site contraction is
$eZ_a^*D_a/V$. The alternative mode contraction replaces $D$ with
$U_s^T U_s M D$ for row displacements satisfying $U M U^T=I$.
Sum whole degenerate groups. Site and mode terms are alternative decompositions
of the same ionic response. Both residuals use the measured relaxed-minus-
clamped proper e. The total reconstruction adds the clamped contribution
once. Units are C/m². See projection checks (external reference `src/tests/test_response_partitions.py`).

## Quadratic response

Pass **second_order(strain, delta_p_c_m2, cutoffs, measure="green")**
a common-reference, branch-aligned 3D response in C/m². Use paired
engineering components xx,yy,zz,yz,xz,xy with doubled shear and either
Green or infinitesimal strains. The Hessian enters as half the quadratic
contraction. At least two maximum-component windows and mixed strains
are required. Compare the linear terms, residuals and symmetric Hessians
in each window. Plane strain or symmetry-reduced columns alone cannot
identify all 27 coefficients per response direction.
Checks (external reference `src/tests/test_electric_extensions.py`).


## Rotate constitutive data and change electrical constraints

Supply a proper crystal-to-laboratory rotation, short-circuit elasticity in GPa,
piezoelectric stress constants in C/m² and clamped relative permittivity. Use
engineering shear. The fixed-displacement stiffness uses $C_D=C_E+e^T\epsilon^{-1}e$
in SI units. Fixing all three components of electric displacement differs from the
longitudinal condition of a travelling open-circuit wave.

Run the [rotated_response request](../../examples/analysis_controls/rotated_response/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
