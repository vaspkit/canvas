# Surface energies, separation and Wulff shapes

Start with a **bulk** cell for energy, stress, convergence or wulff. Use an
**existing stack** with its sheets parallel to xy for cleavage, exfoliation or
binding. The supplied bulk lattice and internal coordinates define the bulk
reference. Optimize them beforehand at the desired pressure or strain. Use the
same potential, composition convention and in-plane strain throughout.

## Workflow

![Slab surface energy — Compute the excess per equivalent face and optionally select Wulff family minima.](figures/surface.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A["Python, task.in or task.json"] --> B{"Input geometry"}
    B -->|Bulk| C["Bulk reference energy and stress"]
    C --> D["Integer plane basis and occupied atomic planes"]
    D --> E["Distinct terminations and face equivalence"]
    E --> F["Apply constraints and relax at fixed lattice or evaluate static slab"]
    F --> G{"Converged or static?"}
    G -->|No| X["Stop and inspect the slab"]
    G -->|Yes| H["Check composition, reservoirs and final face symmetry"]
    H --> I["Two-face excess, layer spacings, rumpling and stress"]
    I --> J{"Selected mode"}
    J -->|Convergence| K["Thickness and periodic vacuum scans"]
    J -->|Wulff| L["Lowest eligible energy per family"]
    L --> M["Half-space intersection and facet fractions"]
    J -->|Energy or stress| Z["ExtXYZ, numerical JSON, report and separate figures"]
    K --> Z
    M --> Z
    B -->|Stack| N["Identify sheets and group fragments"]
    N --> Y["Evaluate isolated reference fragments"]
    N --> O["Translate groups at fixed registry"]
    O --> P["Record energies and force-derived traction"]
    Y --> W["Subtract the initial stack energy and normalize per interface"]
    P --> W
    W --> Q["Check residual and interior extrema"]
    P --> Q
    Q --> R["Conditional equilibrium gaps and two-block breathing estimate"]
    R --> Z
    classDef bulk fill:#e1efff,stroke:#3372b0,color:#113a65
    classDef layers fill:#def6eb,stroke:#248660,color:#184d36
    classDef output fill:#eee8ff,stroke:#7247b8,color:#3f286c
    class C,D,E,F,H,I bulk
    class N,O,P,Q,R,Y,W layers
    class K,L,M,Z output
```

</details>

## Run a calculation

See the [worked examples](../../examples/surface/README.md). The following
INI file requests a single orientation. Replace the file paths as needed.

```ini
[system]
task_type = surface
input_structure = POSCAR

[potential]
potential_type = eam
potential_file = Al_zhou.eam.alloy

[surface]
surface_type = energy
miller_index = [1, 1, 1]
layers = 12
vacuum = 15.0
force_tol = 0.00001
output_prefix = al111
```

```bash
python -m canvas.surface --template surface
python -m canvas.surface --run task.json --validate-only
python -m canvas.surface --run task.in
python -m canvas.surface --run task.json
```

The shared manifest reader resolves paths relative to the manifest. The JSON
request must declare schema_version "1.0". Use separate prefixes to preserve
previous results. The [example JSON](../../examples/surface/task.json)
uses the same Wulff calculation as the example INI.

```python
from canvas import EAMPotential, Structure, SurfaceEngine, SurfacePlotter

bulk = Structure.from_poscar("POSCAR")
pot = EAMPotential("Al_zhou.eam.alloy")
result = SurfaceEngine(
    bulk, pot, surface_type="convergence", miller_index=[1, 1, 1],
    layer_counts=[8, 12, 16], vacuum_widths=[5, 10, 15],
    force_tol=1e-5, auto_plot=False, output_prefix="al_scan",
).run()
print(result.checks)
SurfacePlotter(result).plot("al_scan")
```

For separation, pass a prepared stack and an appropriate potential.

```python
stack = Structure.from_extxyz("stack.extxyz")
result = SurfaceEngine(
    stack, pot, surface_type="exfoliation", layer_gap=2.5,
    separation_range=[-0.5, 10.0], separation_step=0.05,
    output_prefix="peel",
).run()
print(result.rows[0]["work_j_m2"])
```

Use a stack-specific potential in this example. A single-element Al EAM table
cannot describe a layered compound. Check whether the model reproduces
interlayer forces before interpreting a computed minimum.

## Parameters

| Key | Default | Interpretation |
| --- | --- | --- |
| surface_type | energy | energy, stress, convergence, wulff, cleavage, exfoliation or binding |
| miller_index | [0,0,1] | Nonzero integer triple in the input basis. Common factors are removed. |
| layers | 12 | Number of occupied atomic planes. A sheet may contain several planes. |
| vacuum | 15 | Total initial free height in Å, half on either side of a cut slab. |
| termination | 0 | All distinct starts. Use a positive one-based ID to select one. |
| symmetric_only | false | Require equivalent faces both before and after relaxation. |
| fixed_layers | 0 | Number of bottom atomic planes held fixed. Breaks face equivalence. |
| relax_atoms | true | L-BFGS ionic relaxation for cut slabs only. All separation scans are rigid. |
| force_tol, max_iters | 0.001, 300 | Maximum mobile force in eV/Å and relaxation step cap. Nonconvergence stops the run. |
| chemical_potentials | empty | Comma-separated element=value reservoirs in eV/atom or Python dictionary. Required for nonstoichiometric cuts. |
| layer_gap | 2.5 | Successive heights separated by more than this distance in Å start a new sheet. |
| split_after | 0 | Cleavage only. Number of sheets in the lower block. Zero uses floor(N/2). |
| separation_range | [-0.3,10] | Rigid displacement bounds in Å. Include zero and a positive endpoint. |
| separation_step | 0.1 | Maximum regular increment in Å. Endpoints and zero are included. |
| layer_counts | [8,12,16] | Strictly increasing plane counts. |
| vacuum_widths | [10,15,20] | Strictly increasing periodic vacuum widths in Å. |
| convergence_tol | 0.005 | Last-step energy or separation residual tolerance in J/m². |
| max_miller_index | 1 | Maximum absolute index for Wulff seed planes. |
| output_prefix | canvas | Path stem. Shared [plot settings](../io/PLOT_CONFIG.md) control PDF export and auto_plot. |

## Slab geometry and energy

For a right-handed row lattice $A$ and reduced indices $h$, use integer rows
$u,v,w$ satisfying $u\times v=h$ and $h\cdot w=1$. The first two span the
plane. Reduce their lengths by integer shears, align $uA$ with x and the
normal with z, then stack successive occupied planes without losing lateral
offsets. The one-face area is $S=|uA\times vA|$. Use an unconstrained bulk
input and impose constraints in the cut frame. Plane order and orientation
refer to this cell, which need not be conventional.

A species-preserving bijection under a planar lattice isometry and translation
identifies duplicate cuts. Reversal is allowed when no bottom planes are fixed.
Initial and relaxed face checks use 1e-5 and 1e-4 Å tolerances, respectively.
Inspect the initial and final structures for reconstruction. Rumpling is the
height range within each initial plane. Spacings are differences of consecutive
mean heights. These diagnostics do not search for larger-period reconstructions.

For $r=N_{\rm slab}/N_{\rm bulk}$ use $E_{\rm ref}=rE_{\rm bulk}$ for
stoichiometric slabs. Otherwise supply $E_{\rm ref}=\sum_i N_i\mu_i$.
The reservoirs must reproduce the bulk energy within 1e-5 eV/atom.
Check competing phases independently.

$$
\Gamma=\gamma_{\rm top}+\gamma_{\rm bottom}
 =\frac{E_{\rm final}-E_{\rm ref}}{S},\qquad
G_{\rm relax}=\frac{E_{\rm initial}-E_{\rm final}}{S}.
$$

Only equivalent faces receive $\gamma=\Gamma/2$ and $G_{\rm relax}/2$.
Negative energies are retained. For example, even NaCl (111) slabs can have
opposite terminations. An odd plane count can instead yield two distinct
symmetric slabs with different compositions. This module has no polar
electrostatic compensation or dipole correction.

For stoichiometric cells with tensile-positive stresses and the local frame
$Q$ stored by columns, the in-plane excess stress summed over both faces is

$$
\tau_{\alpha\beta}^{\rm sum}
=\frac{V_s\sigma^s_{\alpha\beta}
-rV_b(Q^T\sigma^bQ)_{\alpha\beta}}{S},
\quad \alpha,\beta\in\{x,y\}.
$$

Both virials use the actual cell volumes, including vacuum. The potential
must return volume-normalized 3D stress. Divide by two only for equivalent
faces. One eV/Å² is approximately 16.021766 J/m² or N/m.

**Convergence** holds the open normal for the thickness series. The vacuum
series enables periodicity along z at fixed plane count to expose image
interactions. The last two values of each series are compared separately.
Verify that the same termination and stoichiometry persist. Two nearby
energies alone cannot exclude oscillations or convergence to a wrong state.

## Layered systems

![Layer separation — Compare isolated fragments with the unshifted stack and scan gaps separately for traction and equilibrium.](figures/surface_layers.svg)

In the diagram, $E_i$ are isolated fragment energies, $E_0$ is the
unshifted stack energy, $N$ counts opened interfaces and $S$ is the
in-plane area of one interface.

A finite stack is opened along z. For z-periodic input the largest normal
gap defines the cut. Use a pre-cut stack for a specific registry or surface.
The first two lattice vectors must be in xy. Periodic c must be parallel
to z. Verify group_ids before interpreting results.

| Mode | Isolated fragments | Number of opened interfaces $m$ |
| --- | --- | --- |
| cleavage | Two blocks across the chosen gap | 1 |
| exfoliation | Top sheet and the remaining stack | 1 |
| binding | Every sheet separately | Number of sheets minus one |

Let $g_i$ be the zero-based fragment ID of atom $i$ and $d$ the imposed
increment. All atoms in group $g_i$ translate by $g_i d$ along z. For a
single opened gap, the lower block remains fixed.

$$
W=\frac{\sum_j E_j^{\rm isolated}-E(0)}{mS},\qquad
U(d)=\frac{E(d)-E(0)}{mS},\qquad
t(d)=\frac{-\sum_i g_i F_{i,z}}{mS}.
$$

Positive work means energy is required to separate the supplied stack.
The final residual is $U(d_{\max})-W$. The reported peak is the largest
sampled traction from the grid minimum onward. Require both interior flags,
a small residual and step refinement before reporting an ideal strength.
A positive-curvature three-point quadratic fit around an interior minimum
gives the fitted change in each gap. For two rigid blocks only,

$$
\nu=\frac{1}{2\pi}\sqrt{E''(d_*)\left(M_1^{-1}+M_2^{-1}\right)}.
$$

The conversion from eV, Å and amu to THz uses the CANVAS frequency constant.
This estimate excludes internal modes and does not replace a phonon calculation.
For more than two fragments the scan describes equal gap changes only.
Repeat with thicker blocks to approach a bulk cleavage limit.

## Wulff construction and files

![Wulff construction — Eligible cuts, Family minima, Wulff shape, Facet fractions](figures/surface_2.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Each symmetry family contributes a positive face energy to the Wulff construction.
    A["Enumerate Miller families up to the index limit"] --> B["Generate terminations with equivalent faces"]
    B --> C["Evaluate the requested slabs and check final face symmetry"]
    C --> D{"Eligible cuts and equivalent final faces?"}
    D -->|No| X["Stop and inspect terminations and slab thickness"]
    D -->|Yes| E["Select the lowest surface energy in each family"]
    E --> F{"All selected energies positive?"}
    F -->|No| Y["Reject the construction"]
    F -->|Yes| G["Intersect half-spaces for symmetry-related normals"]
    G --> H["Measure facet polygons and sum areas by family"]
    H --> I{"Area fractions sum to unity?"}
    I -->|No| Z["Check unresolved facets and plane normals"]
    I -->|Yes| J["Return unit-volume vertices and family fractions"]
```

</details>

For each symmetry family use the minimum positive energy among available
equivalent-face terminations. A nonpositive selected energy stops construction.
Intersect the supporting half-spaces

$$
\hat n_h\cdot x\le\gamma_h,\qquad
\hat n_h=A^{-1}h/\|A^{-1}h\|.
$$

Facet polygons give family area fractions. Output vertices have unit enclosed
volume. Wulff results are conditional on the plane cutoff, plane count and
eligible terminations. Polar faces with distinct energies need another
treatment. Increase the index bound and test each family before publication.

- **_surface.json** holds numerical rows, origin maps (one-based input indices),
  Cartesian frame, shifts, forces expressed as traction, scan checks or geometry.
  Wulff face family and vertex indices are zero-based. Only selected rows
  enter the Wulff result. All evaluated initial and final slabs are saved.
- **_surface_report.txt** summarizes applicable quantities. **_surface/**
  contains numbered initial/final ExtXYZ files or the opened stack.
- Separate default PDFs cover energy, stress in stress mode, thickness,
  vacuum, separation work, traction or frameless Wulff shape as applicable.
  No partial calculation should be interpreted as a completed result.

See independent comparisons (local archive `benchmark/surface/README.md`) for units,
reference models, validation scope and observed errors.

The [fracture task](../fracture/README.md) reuses the slab partition and shift
grid and optionally relaxes internal atoms at fixed grip displacement.
Surface separation itself remains rigid.

### Chemical potential envelopes

Use `canvas.surface.thermodynamics.surface_envelope` with rows containing
`name`, `area_a2`, `excess_ev` and signed `amount` of the open species,
plus a chemical potential interval in eV. Energies are measured after
subtracting fixed references at zero open chemical potential. The
envelope is exact for linear excesses. Single-face lines are available
only if the faces are known to be equivalent.

Use `adsorption_states` on a common clean slab. Supply one row per relaxed
state with `name`, `count`, `status` and `energy_ev`. Only states labeled
`intact` enter the excess diagram relative to the supplied gas reference.
Other outcomes remain in the returned list. The chemical potential here
is relative to that gas energy.

### Contact angle

Use `canvas.surface.thermodynamics.contact_angle(radius_a, height_a, surface_z_a=0., exclude_a=.5)`
on one axisymmetric density contour at a time. The surface and excluded
layer are in Å. Fit separate frames and check bin and reference-plane
sensitivity before interpreting an equilibrium contact angle.
