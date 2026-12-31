# Coherent planar interfaces

Use **adhesion** for two free slabs or sheets, **formation** for a periodic
bicrystal of two materials, and **grain_boundary** for two orientations of
one crystal. All three modes use the same potential for the assembled system
and its references. See the [examples](../../examples/interface/README.md)
and independent checks (local archive `benchmark/interface/README.md`).

## Workflow

One open contact uses separated slabs at the same in-plane strain.

![Work of adhesion — Matched slabs, Separated slabs, Joined slabs, Energy difference, Work of adhesion](figures/interface.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A["Python, INI, JSON, direct CLI or MCP"] --> B["Read lower and upper crystals or reuse one host"]
    B --> C["Cut selected planes or retain open sheets"]
    C --> D["Rotate upper lattice and enumerate integer cell pairs"]
    D --> E{"Match inside area and strain limits?"}
    E -->|No| X["Stop with diagnostic"]
    E -->|Yes| F["Keep substrate fixed and apply upper stretch"]
    F --> G{"Reference convention"}
    G -->|Adhesion| H["Two separate slabs and one open contact"]
    G -->|Formation or grain boundary| I["Matched bulk references and two periodic contacts"]
    H --> J["Sample fractional registry grid"]
    I --> J
    J --> K["Static evaluation or normal relaxation"]
    K --> P{"Stalled EAM adhesion relaxation?"}
    P -->|Yes| Q["Refine isolated cutoff contacts within remaining steps"]
    Q --> L{"All energies and stationary states accepted?"}
    P -->|No| L
    L -->|No| X
    L -->|Yes| M["Normalize by area and contact count"]
    M --> N["Rank by total energy and save structures, JSON, report and figures"]
    classDef geom fill:#e4efff,stroke:#3474bb,color:#143b68
    classDef energy fill:#def6eb,stroke:#248660,color:#184d36
    classDef stop fill:#ffe6e0,stroke:#bb402c,color:#702c21
    class B,C,D,F geom
    class H,I,J,K,M,N energy
    class X stop
```

</details>

## Quick start

Use the supplied [Cu/Ni input](../../examples/interface/task.in) or create a
manifest with local files. Paths are relative to the manifest. The potential
must describe all species and their cross interactions.

```ini
[system]
task_type = interface
input_structure = Cu.vasp

[potential]
potential_type = eam
potential_file = CuNi.eam.alloy

[interface]
interface_type = adhesion
upper_structure = Ni.vasp
translation_grid = [2, 2]
gap = 1.95
output_prefix = cu_ni
```

```bash
python -m canvas.interface --template interface
python -m canvas.interface --run task.json --validate-only
python -m canvas.interface --run task.in
python -m canvas.interface --run task.json
```

Use the same inputs with interface_type = formation to replace the free
surfaces with a second periodic contact. For a Cu [001] twist, remove
upper_structure and replace the interface section with the following.

```ini
[interface]
interface_type = grain_boundary
twist_angle = 36.86989764584402
gap = 1.8075
translation_grid = [2, 2]
relax_atoms = true
max_iters = 1500
force_tol = 0.00001
output_prefix = sigma5
```

```python
from canvas import EAMPotential, InterfaceEngine, InterfacePlotter, Structure

lower = Structure.from_poscar("Cu.vasp")
upper = Structure.from_poscar("Ni.vasp")
potential = EAMPotential("CuNi.eam.alloy")
result = InterfaceEngine(
    lower, potential, upper=upper, interface_type="formation",
    translation_grid=[2, 2], gap=1.95, auto_plot=False,
    output_prefix="joined",
).run()
print(result.match, result.rows[result.best_id - 1])
InterfacePlotter(result).plot("joined")
```

## Parameters and geometry

| Key | Default | Definition |
| --- | --- | --- |
| interface_type | adhesion | adhesion, formation or grain_boundary |
| upper_structure | empty | Native POSCAR or ExtXYZ path. Alternatively pass upper in Python. Omit both for grain_boundary. |
| lower_miller, upper_miller | [0,0,1] | Oriented planes in each input basis. |
| lower_layers, upper_layers | 8 | Counts of occupied atomic planes per bulk cut. |
| lower_cut, upper_cut | 1 | One-based start plane within one oriented repeat, before symmetry reduction. |
| twist_angle | 0 | Counterclockwise degrees about +z after aligning the cut frames. |
| max_area_multiple | 25 | Largest positive determinant on either side. |
| max_strain | 0.04 | Maximum absolute principal stretch minus one in magnitude. Grain boundaries require zero mismatch. |
| gap | 2.0 | Initial outermost-plane spacing at each contact in Å. |
| vacuum | 15 | Total free height in Å for open geometries. |
| translation | [0,0] | Starting fractional shift in the matched basis. |
| translation_grid | [1,1] | Positive integer counts along the two matched lattice rows. |
| relax_atoms | false | Enable z-only FIRE/L-BFGS relaxation at fixed lateral registry and cell. |
| force_tol, max_iters | 0.001, 300 | Maximum normal force in eV/Å and iteration budget per relaxation. |
| output_prefix | canvas | File stem for this run. Use separate stems for independent runs. |

Supply static unconstrained structures without per-atom properties. For
adhesion of already prepared sheets, use ExtXYZ with PBC T T F, both periodic
vectors in xy, and an unwrapped contiguous sheet. The cut and layer settings
are ignored on a pre-cut side. A periodic POSCAR is treated as bulk.
Choose lattice parameters and internal positions before starting. The bulk
reference retains the supplied normal strain and internal coordinates.
Inspect close contacts and final structures before interpreting a result.

## Matching and energy conventions

For in-plane row lattices $A,B$, rotation $R$ and positive integer determinants,
the common cell satisfies

$$
C=M A=N B R F,\qquad F=F^T,\qquad
\max_i|\lambda_i(F)-1|\le\epsilon .
$$

Enumerate lower Hermite forms by area, reduce their rows and bound the
upper integer search using $\|u-v\|\le\epsilon\|v\|/(1-\epsilon)$ for
$uF=v$. Prefer the smallest substrate area, then the smallest maximum strain.
The upper block takes all in-plane mismatch. The stored tensor is $F-I$
in the pre-alignment plane frame. A final rigid rotation aligns the first
common row with x. The imposed twist is measured relative to the generated
surface bases. Inspect both matrices for nonconventional inputs.

The sampled translations are $(u_0+i/n_u,v_0+j/n_v)\bmod 1$. The lowest
sampled total energy receives best_id. Equivalent points may tie within
roundoff. With $S=|\det C|$, adhesion uses one open contact and isolated
slabs at the same coherent strain and registry constraints,

$$
W_{\rm ad}=(E_L^{\rm slab}+E_U^{\rm slab}-E_{\rm joined})/S .
$$

Positive work favors adhesion. With relaxation enabled the separate slabs
also relax normally. For formation and grain_boundary, periodicity creates
two contacts. Use the coherent bulk energy of each material scaled to the
number of atoms in its block,

$$
\bar\gamma=\frac{E_{\rm joined}-r_LE_L^{\rm bulk}-r_UE_U^{\rm bulk}}{2S},
\qquad r_i=N_i^{\rm block}/N_i^{\rm bulk}.
$$

For a periodic bicrystal, subtract the coherent bulk references and count both interfaces.

![Periodic interface energy — Periodic cell, Bulk references, Bicrystal, Excess energy, Interface energy](figures/interface_periodic.svg)

Each block must preserve its bulk stoichiometry. The result is an average
when the two contacts differ. The value includes any residual elastic
energy from the imposed cell constraints. The code uses eV and Å internally
and reports J/m². Relative energies are $(E-E_{\min})/(mS)$ in mJ/m² with
$m=1$ or $2$. No clipping of signed excess energies is applied.

## Relaxation at an EAM cutoff

For the relaxed Cu/Ni grid (local archive `benchmark/interface_segregation_20261212/README.md`)
start with [relaxed.in](../../examples/interface/relaxed.in) or
[relaxed.json](../../examples/interface/relaxed.json). These inputs use `relax_atoms = true`, `force_tol = 1e-5` and `max_iters = 1500`.
Normal forces are the z components in the aligned slab. The registry, cell
and lateral coordinates remain fixed. FIRE and L-BFGS run first. A failed
adhesion step can use the remaining budget for a one-sided stationarity
check on either an isolated reference or the joined cell. If a trial
geometry violates the distance guard during refinement, a backtracking
line search resumes from the last accepted step. The iteration budget
still applies. A failed model evaluation propagates to the caller.

For a pair with periodic separation $\mathbf d$, retain the fixed components
$\mathbf d_f$ and write the mobile components as $\mathbf d_m$.
An isolated contact at the EAM cutoff $r_c$ requires
$R=\sqrt{r_c^2-\|\mathbf d_f\|^2}$. For a normal-only slab this is the
absolute z separation. For free [substitutions](../segregation/README.md)
$R=r_c$. Candidate pairs must lie within $10^{-6}$ Å of the cutoff.
Identical image constraints count once. Ambiguous or shared-atom contacts
are rejected.

Hold the pair midpoint fixed during each projection and set the mobile
separation to $(R-10^{-10}\,\mathrm{Å})\mathbf u$, with
$\mathbf u=\mathbf d_m/\|\mathbf d_m\|$. The optimizer can still move
the midpoint. The derivative of this radial projection is proportional
to $I-\mathbf u\mathbf u^\mathsf{T}$. The original potential supplies
all energies and forces. If the inner offset would raise the initial
energy, check the contact itself.

For each pair individually, the outward generalized force is
$g=(\mathbf F_j-\mathbf F_i)\cdot\mathbf u/2$ in eV/Å, using mobile
components. At $R\pm h$, with $h=10^{-8}$ Å, require $g_->0>g_+$.
Check continuity via
$|E_+-E_-+h(g_-+g_+)|\le 128\epsilon_{\rm mach}\max(1,|E_{\rm start}|)$
with energies in eV. The maximum force per atom after projection onto
the allowed tangent space must meet `force_tol` on both sides and at
the returned point. The active pairs must persist and the energy cannot
increase beyond the same roundoff allowance. Failed checks stop the run.

A successful cutoff check adds `relaxation.status = "cutoff_stationary"`
to the affected JSON row or reference. Inspect `force_converged`,
`raw_fmax_ev_a`, `tangent_fmax_ev_a`, one-based `contact_ids`, both
one-sided forces and `total_steps`. The report keeps the unprojected
mobile force. This is a first-order test of a nonsmooth minimum and
does not establish mechanical stability or a global minimum.

## Files and limitations

- **_interface.json** contains the integer matrices, strain, basis, one-based
  input origins for each block, contact count, area, reference energies and
  multipliers, and rows in sampling order. **value_j_m2** follows the mode.
- **_interface_report.txt** ranks the registries by joined energy. The
  **_interface/** directory holds separate references and numbered ExtXYZ
  initial and final structures. A failed relaxation stops the run. Partial
  files and old files from a previous prefix are not evidence of completion.
- **_interface_energy.pdf** and, for multiple points, **_interface_registry.pdf**
  use [shared plot settings](../io/PLOT_CONFIG.md). Registry colors denote
  sampled relative energies without interpolation.

This is a coherent fixed-orientation search. It does not optimize twist,
change atomic populations, search reconstructions, relax lateral coordinates,
or isolate two inequivalent periodic boundaries. A single registry, gap or
thickness cannot establish a ground-state interface energy. Refine the
registry grid, test alternative cuts and thicknesses, and verify the model
against data for the relevant chemical environments.

### Elastic sharing and local registry

Use `canvas.interface.matching.shared_matches(a, b, angle, limit=8, tolerance=.02, stiffness_nm=[100.,120.])`
for 2×2 lattice rows in Å at a given rotation in degrees. This ranks
matches by the sum of two diagonal principal-strain costs per common
area in J/m². Absolute area breaks ties. Positive sheet stiffnesses
are in N/m. The strain bound applies separately to each unconstrained
sheet optimum. The original rigid-substrate builder keeps its default.

Use `reconstruction` with a boolean lower-layer mask, a primitive
substrate basis referenced to the cell origin and same-strain isolated
energies. It reports registry coordinates, displacements relative to
lower-layer drift and signed binding per area.

### Grain-boundary motion

`canvas.interface.matching.boundary_motion` uses fractional two-grain
centers and fractional z coordinates of one or more boundaries in a fixed
orthorhombic cell. Match IDs before calling it. Every per-frame displacement
must be smaller than a half cell. The output separates relative slide
from normal migration after subtracting the mean grain drift.


## Compare local registry elasticity with an atomistic reconstruction

Give one registry vector per node in Å, distinct periodic links with positive 2 by 2
stiffness blocks in eV/Å² and Fourier harmonics per node. Wavevectors include
$2\pi$. Use a matched unwrapped relative displacement for each atomistic node and a
relaxed minus original energy for the same patch. RMS errors include uniform
relative sliding. A small stationary residual establishes numerical force balance,
not the accuracy of the adhesion approximation.

Run the [relax_registry request](../../examples/analysis_controls/relax_registry/task.json)
with `canvas --run task.json --result-file result.json` in the example directory.
