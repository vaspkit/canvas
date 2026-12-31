# Rigid and internally relaxed mode-I fracture

Calculate cleavage work, interfacial work of separation, normal traction,
ideal tensile strength, critical opening, a universal binding energy
relation (UBER) fit and a fixed-inventory Rice–Wang comparison. By default the two
blocks translate rigidly. Only their relative normal position changes.
The in-plane lattice, registry and internal coordinates stay fixed.

## Workflow

![Opening and separation — Scan rigid openings or relax the interior, refine unstable trials when enabled and track separation on accepted relaxed steps.](figures/fracture.svg)

<details>
<summary>Show detailed workflow</summary>

~~~mermaid
flowchart TD
    A["Python, CLI, INI, JSON or MCP"] --> B{"Bulk cleavage?"}
    B -->|Yes| C["Build the selected Miller slab"]
    B -->|No| D["Open the supplied interface at the outer cell seam"]
    C --> E["Identify planes and split into two blocks"]
    D --> E
    E --> F["Make clean and optional substitutional structures"]
    F --> R{"Relax internal atoms?"}
    R -->|Yes| S["Clamp outer planes and relax isolated fragments"]
    S --> T["Move upper block incrementally and minimize interior forces"]
    T --> U{"Force tolerance met?"}
    U -->|No or unstable| X{"Adaptive trial available?"}
    X -->|Yes| T2["Rollback, bisect or relax from isolated surfaces"]
    T2 --> U
    X -->|No convergence| V["Stop at a required point or exhausted interval"]
    U -->|Accepted| W["Track the widest internal gap and record forces and energy"]
    W -->|More shifts| T
    W -->|Last shift| Y["Check fragment separation and sampled peak"]
    Y --> N
    R -->|No| G["Evaluate separated halves and signed opening scan"]
    G --> H["Compute input work and normal traction"]
    H --> I{"Force root bracketed?"}
    I -->|Yes| J["Refine rigid equilibrium and its work"]
    J --> K{"Bound state, energy tail and tensile peak resolved?"}
    K -->|Yes| L["Refine peak and fit UBER"]
    K -->|No| M["Keep data and diagnostic status"]
    I -->|No| M
    L --> N["Compare clean and solute work where available"]
    M --> N
    N --> O["Write ExtXYZ, DAT, JSON, report and separate figures"]
~~~

</details>

## Quick start

Use the [examples](../../examples/fracture/README.md) with a compatible
potential. From that folder, after setting the local file paths, run

~~~bash
python -m canvas.fracture --template fracture --format json --output new.json
python -m canvas.fracture --run Cu001.in
python -m canvas.fracture --run Sigma5.json
~~~

~~~python
from canvas import EAMPotential, FractureEngine, Structure

host = Structure.from_extxyz("Sigma5.extxyz")
model = EAMPotential("CuNi.eam.alloy")
result = FractureEngine(
    host, model, fracture_type="grain_boundary", split_after=8,
    dopant="Ni", solute_sites=[71], output_prefix="cu_sigma5"
).run()
print(result.curves["clean"]["status"], result.rice_wang)
~~~

## Parameters in the fracture section

| Key | Default | Meaning |
| --- | --- | --- |
| fracture_type | cleavage | Bulk cleavage, interface or grain_boundary |
| miller_index | [0, 0, 1] | Plane in the supplied periodic bulk basis |
| layers | 12 | Occupied planes in the bulk cut |
| termination | 1 | One-based starting plane in the bulk repeat |
| split_after | 0 | Number of lower planes. Zero uses floor of half the detected count |
| layer_gap | 0.3 | Adjacent z gaps larger than this value in Å separate planes |
| vacuum | 16 | Total outer padding in Å at maximum shift |
| separation_range | [-0.4, 8.0] | Signed rigid shifts in Å including zero and positive tension |
| separation_step | 0.05 | Maximum grid interval in Å. Zero shift is included |
| convergence_tol | 0.001 | Absolute terminal energy residual in J/m² |
| relax_atoms | false | Enable incremental, fixed-cell internal relaxation |
| adaptive_step | false | Enable rollback, refinement and surface restarts in relaxed mode |
| fixed_layers | 1 | Number of clamped planes at each outer end in relaxed mode |
| force_tol | 0.001 | Maximum norm of free force components per atom in eV/Å |
| max_iters | 500 | Maximum iterations per minimization attempt |
| dopant | empty | Optional substitution species |
| solute_sites | [] | One-based indices in the prepared slab, replaced together |
| output_prefix | canvas | Output stem, relative to the manifest or Python working directory |

Bulk cleavage uses the [surface builder](../surface/README.md). Supply a
right-handed bulk cell without positional constraints. The three bulk cut
options do not cut a prepared interface. For interface and grain_boundary
use a prepared xy slab or [bicrystal](../interface/README.md), periodic
in a and b. For periodic c, use a positive normal c vector and place the
outer seam away from the intended fracture plane. The code wraps z into
one repeat and removes normal periodicity before scanning. Only the
internal cut is charged. Inspect group_ids (0 lower, 1 upper) and the
initial gap, especially for rumpled structures. Inspect the clean ExtXYZ
before selecting solute IDs in a generated slab.

## Incremental internal relaxation

Turn on `relax_atoms` in the same fracture section or pass it as a Python
keyword. See the [INI](../../examples/fracture/relaxed.in) and
[JSON](../../examples/fracture/relaxed.json) examples. The public call signatures
and the default rigid calculation are unchanged.

The initial plane labels define two permanent grips and the initial cut.
Leave at least one mobile plane per side. All grip coordinates are fixed
during minimization. The interior is free in x, y and z unless the input
slab already restricts lateral components. Internal z constraints are
rejected. Bulk cuts require an unconstrained bulk input.

The scan starts at the lower bound. Set the range to [0, 8] Å to avoid
precompression. Each increment translates the original upper block as a
starting guess. Only the top grip must retain that translation. The lower
grip stays in place. L-BFGS-B minimizes over free Cartesian coordinates.
With the default fixed grid, FIRE can use the remaining iteration budget.
A step that still exceeds the threshold aborts the run. The trajectory can
contain the converged prefix. Use a fresh output stem.

For grip shift $s_j$, the energy $E_j$ is a local minimum reached from
the preceding step. The traction and signed geometric clearance are

$$
T_j=-\frac{1}{A}\sum_{i\in G_{\rm top}}F_{iz},\qquad
g_j=\min_{i\in U}z_i-\max_{i\in L}z_i .
$$

The force sum uses unmasked reactions. The gap uses the original upper
and lower memberships. Intermixing can produce negative clearance. The
reference work uses independently relaxed fragments with the same outer
clamps and the relaxed zero-shift frame. It is an endpoint energy
difference. The area under a path with irreversible jumps may differ.
Rice–Wang loss uses these same zero-shift and isolated references.

In relaxed mode `strength_gpa` is the highest sampled tensile reaction
at nonnegative shift and `critical_opening_a` is the corresponding grip
shift from input. A positive interior peak, positive final clearance
and agreement with the isolated energy within `convergence_tol` are
required. Otherwise both values are null and the raw data remain available.
Inspect the path for fracture away from the chosen plane or solute migration.
No rigid equilibrium refinement or UBER fit is applied to this path.
Check step size, mobile thickness, grip placement and cell size separately.

The zero-shift ExtXYZ holds relaxed coordinates. Each `*_path.extxyz`
contains converged frames in grid order with forces and masks.
`*_relaxation.dat` adds displacement, signed clearance and maximum mobile
force. JSON includes both isolated residual forces, per-step residuals,
clearances and the reference energy discrepancy. Figures use grip shift.
See the relaxed LAMMPS comparisons (local archive `benchmark/fracture/relaxed/README.md`).

### Adaptive opening and fracture plane tracking

Set both `relax_atoms` and `adaptive_step` to true. Use the same keys in
[INI](../../examples/fracture/adaptive.in), [JSON](../../examples/fracture/adaptive.json)
or Python keywords. The CLI accepts `canvas --run adaptive.in` and
`python -m canvas.fracture --run adaptive.json`. The MCP tool
`execute_request` accepts the full JSON document as `request` within
an authorized workspace. Use relative paths inside that workspace.

The adaptive grid starts from the ordinary grid. A failed force check or
a tensile reaction drop exceeding both 25% of the last positive reaction
and ten times the atom count times the force tolerance triggers rollback.
Bisect until a further half step would be below one eighth of the largest
nominal interval. The drop test is a refinement heuristic. It does not
certify a mechanical instability. Adaptive trials cap the FIRE fallback
at 20 iterations within the per-attempt budget.

At positive displacement, a persistent drop, failed trial or energy above
the sum of isolated energies initiates a second relaxation from the
translated relaxed surfaces. Only this restart uses a tighter L-BFGS-B
component target of min(force_tol / √3, 1e−7 eV/Å). The final acceptance
criterion remains the requested maximum mobile force. After the central
restart converges, relax two additional seeds from its coordinates, shifting
all free z components together by −0.01 and +0.01 Å. Grips and constrained
components stay fixed. Discard unconverged probes and retain a candidate
only if its energy is lower by more than 1e−8 eV. Each probe has its own
iteration budget. This local check can resolve competing nearby states
but cannot guarantee the global minimum. See the
Cu/Ni comparison (local archive `benchmark/regression/cuni_refine/README.md`).

Prefer the lower converged energy and keep
continuation for differences within 1e-8 eV. A new basin may become
accessible before the metastable branch ends. This protocol does not
determine a global minimum or a kinetic fracture trajectory.

When both trials fail, restore the previous state and try an intermediate
replacement up to a quarter nominal interval ahead, bounded by the next
target and maximum step from the last accepted frame. Do not bisect back
into a rejected interval. The first frame, zero and the endpoint are
mandatory. Abort if no forward trial is available. Inspect `step_events`
for rejected displacements, trial energies and restarts. Use each curve's
own `shift_a` vector. Clean and substituted runs may have different grids.

For each relaxed frame sort the atomic heights between the two inner grip
faces. The candidate plane has width $g = \max_i(z_{i+1}-z_i)$ and
center $z_c=(z_{i+1}+z_i)/2$ at that maximum. The first maximum wins ties.
`*_planes.dat` records shift, width, center in Å, original one-based layer
IDs, atom count below the gap and initialization. The gap can move while
the crystal is intact. This planar diagnostic cannot resolve multiple
cracks, bridging ligaments or a rough three-dimensional crack front.

At the endpoint repartition by $z_c$ and compare atom IDs. If membership
changes, independently relax the resulting fragments from the final frame
with their original grips. A positive gap, agreement of the final energy
with the fragment sum within `convergence_tol` per unit area, and a final
reaction no larger than the atom count times `force_tol` are required
for `actual_separation_converged`. The verified `actual_work_j_m2` uses
this fragment sum and the joined zero-shift energy. `plane_migrated` is
null when unverified. The reference work and Rice–Wang comparison always
use the requested partition. A migrated adaptive path retains the sampled
peak but does not assign strength to the requested plane.

See the LAMMPS checks (local archive `benchmark/fracture/adaptive/README.md`)
and [interface check](../../examples/fracture/check_interfaces.py).

## Rigid energies and strength

Let $s$ be displacement from the input, $A$ the in-plane area, $E(s)$
the cell energy and $E_L,E_U$ energies of separately evaluated blocks.
All structures in one curve have the same total atom inventory.

$$
G(s)=\frac{E(s)-E(0)}{A},\qquad
W(s)=\frac{E_L+E_U-E(s)}{A},\qquad
T(s)=-\frac{1}{A}\sum_{i\in U} F_{iz}(s).
$$

Positive traction resists opening. The single-cut work includes both
created faces. For equivalent faces the energy per face is $W/2$.
The code uses eV and Å, with 16.021766208 J/m² per eV/Å² and
160.21766208 GPa per eV/Å³. The underlying scan is shared with surface.

The neighbors of the lowest sampled energy must bracket a change
from negative to positive traction.
A scalar root search gives $s_0$ at zero traction. The raw input work
is $W(0)$ and the equilibrium work is $W(s_0)$. For $d=s-s_0>0$,
refine the detected positive local traction maxima by bounded optimization.
Report the largest resolved value and its opening $d_c$ in Å. The critical
opening locates peak resistance, not complete decohesion.

For $x=d/\ell$, fit a positive length $\ell$ by unweighted least squares
on positive openings with $W=W(s_0)$ fixed.

$$
G_{\rm fit}(d)=W[1-(1+x)e^{-x}],\qquad
T_{\rm fit}(d)=10\,Wxe^{-x}/\ell,\qquad
T_{\rm fit,max}=10\,W/(e\ell).
$$

The factor 10 converts J/m² per Å to GPa. The model peak occurs at
$d=\ell$. Compare it to the numerical peak and check the energy RMSE.

## Solute work loss

For $N$ simultaneous substitutions the average rigid Rice–Wang potency is

$$
P=\frac{A}{N}\left(W_{\rm clean}-W_{\rm solute}\right).
$$

With area in Å² and work in J/m² divide by 16.021766208 for eV per solute.
Positive potency reduces cohesion. Negative potency increases cohesion.
The input comparison uses the same geometry. The equilibrium comparison
uses each system's own rigid minimum. Coverage is $N/A$ in Å⁻². Each
solute stays on its original fragment. This is a finite-coverage energy
comparison without solute diffusion, thermal reservoirs or reconstruction.
See [Rice and Wang (1989)](https://esag.harvard.edu/rice/148_RiceWang_EmbrittleInterface_MSE89.pdf).

## Results and limitations

- `*_clean.extxyz` and optional `*_solute.extxyz` hold the padded starting slabs.
- `*_clean_fracture.dat` and `*_solute_fracture.dat` contain shift, total energy,
  energy change and traction including compression.
- `*_fracture.json` stores curves, groups, separated energies, residuals, root,
  peak, fit and potency. `*_fracture_report.txt` summarizes the results.
- `*_fracture_energy.pdf` and `*_fracture_traction.pdf` use
  [shared settings](../io/PLOT_CONFIG.md). Resolved plots start at each
  equilibrium. Unresolved plots show shifts from the input for all curves.

Invalid cuts or nonfinite values stop evaluation. Check status for each
curve. A missing bracket, nonpositive work, insufficient tensile samples,
unresolved peak or excessive end residual prevents a strength and fit
claim. Widen the scan or refine the grid. A zero lower bound can miss a
minimum at the input. Check thickness, in-plane size, registry, sampling
and potential validity. These ideal strengths do not predict crack growth,
plasticity or fracture toughness. See independent checks (local archive `benchmark/fracture/README.md`).

### Mixed-mode grip path

Use `canvas.fracture.mixed.mixed_mode(structure, potential, lower, upper, path_a)`
on xy-periodic slabs. Supply boolean grip masks and a displacement sequence
of xyz rows in Å starting at zero. The x and y components are tangential.
The z component is normal. Interior coordinates are relaxed with the
existing fracture solver. The largest gap between the grips gives a
geometric indicator for each sample. Compare traction work against energy
change and refine path spacing. A loop residual can include quadrature
error and structural rearrangement.

### Spherical indentation

`canvas.fracture.mixed.indentation` divides axial load in eV/Å by
projected spherical-cap area. Supply depths, tip radius and all three
specimen dimensions in Å. This is a geometric pressure estimate for
shallow contacts. Pile-up and sink-in require separate measurements.


## Track a connected crack tip

Define reference facet midpoints, zero-based adjacency pairs, initial seeds and a
propagation direction. Supply opening histories in Å and times in ps. Each frame
retains only the connected open cluster. Remote openings are counted separately. An
absent tip yields null velocities on adjacent intervals. This procedure reads a
trajectory and does not integrate fracture dynamics.

Run the [crack_front request](../../examples/analysis_controls/crack_front/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
