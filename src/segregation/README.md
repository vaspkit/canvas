# Neutral defect segregation and solute–vacancy binding

Use a prepared slab, periodic bicrystal or bulk supercell. The calculation
moves a substitutional solute or a vacancy between sites of the same host
element. An optional second vacancy measures solute binding. The input
defines the cell, index order, constraints and defect concentration.

## Workflow

![Site preference — Compare solute sites using the same constraints and subtract the reference energy from the target energy.](figures/segregation.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    A["Slab, bicrystal or bulk cell"] --> B["Validate one-based sites and host species"]
    B --> C["Group pristine sites by projected height"]
    C --> D["Construct the reference and target single defects"]
    D --> E{"Fixed vacancy site supplied?"}
    E -->|Yes| F["Add host, isolated vacancy and solute–vacancy pairs"]
    E -->|No| G["Evaluate independent fixed-cell configurations"]
    F --> G
    G --> K{"Stalled free periodic EAM substitution?"}
    K -->|Yes| L["Restart in Cartesian coordinates and test isolated cutoffs if needed"]
    L --> H{"Finite energies and required convergence?"}
    K -->|No| H
    H -->|No| X["Stop and identify failed calculation"]
    H -->|Yes| I["Subtract reference energy and compute optional binding"]
    I --> J["Save site table, layer statistics, structures and plots"]
```

</details>

## Quick start

From [examples/segregation](../../examples/segregation/README.md), set the
local potential path and run one request. Both formats use the same engine.

```bash
python -m canvas.segregation --template segregation --format json --output new.json
python -m canvas.segregation --run surface.json --validate-only
python -m canvas.segregation --run surface.in
python -m canvas.segregation --run bulk.json
```

```python
from canvas import EAMPotential, SegregationEngine, Structure

host = Structure.from_file("surface.extxyz", backend="native")
potential = EAMPotential("CuNi.eam.alloy")
result = SegregationEngine(
    host, potential, reference_site=25, dopant="Ni",
    defect_sites=[1, 9, 17, 25, 33, 41, 49, 57], output_prefix="cu_ni"
).run()
print(result.layers)
```

For a vacancy profile omit the dopant. For a grain boundary, supply the
assembled [interface](../interface/README.md) ExtXYZ with three periodic
directions. Preserve the open normal for [surface](../surface/README.md)
slabs with `pbc_dimension = 2`. Check masks inherited from previous runs.

## Segregation parameters

| Key | Default | Meaning |
| --- | --- | --- |
| reference_site | 1 | One-based pristine site setting the zero. Choose an interior site for an interior reference. |
| dopant | empty | Empty removes an atom. Otherwise substitute a distinct element. |
| defect_sites | [] | One-based targets in input order. Empty scans all matching host sites except the fixed vacancy. |
| vacancy_site | 0 | Positive index adds binding calculations. Must differ from reference and targets. |
| layer_tol | 0.1 | Maximum projected layer width in Å. |
| relax_atoms | false | Enable independent fixed-cell L-BFGS relaxations respecting site masks. |
| force_tol | 0.001 | Maximum allowed force in eV/Å for relaxation. |
| max_iters | 300 | Step cap for each configuration. |
| output_prefix | canvas | File stem relative to the manifest or Python working directory. |

## Definitions

Let $H$ be the pristine cell, $D_i$ a single substitution or vacancy at
site $i$, and $r$ the selected reference site. Total energies are in eV.

$$
E_{\mathrm{seg}}(i;r)=E(D_i)-E(D_r).
$$

Negative values favor the target. Equal compositions cancel reservoir terms.
For a substitution $S_i$ and vacancy $V_j$, the additional quantity is

$$
E_{\mathrm{bind}}(i,j)=E(S_i)+E(V_j)-E(S_i,V_j)-E(H).
$$

Positive values favor association. The isolated solute remains at the same
initial site in this subtraction. The segregation column always uses single
defects. Neither observable is divided by area or by the number of contacts.
The distance is the initial minimum-image separation in Å under actual PBC.

Layers follow increasing projection onto the unit normal to the first two
lattice vectors, oriented toward the third. Periodic heights wrap over the
normal repeat and nearby images at the seam are grouped together. The layer
width is measured from its lowest member. Site IDs and layer assignments refer
to the initial structure even if atoms move. Inspect final structures for
migration or reconstruction before interpreting relaxed results.

## Free substitution relaxation

Use the [Cu Σ5 example](../../examples/segregation/README.md) with
`dopant = Ni`, `reference_site = 31`, `vacancy_site = 0`, and all
atoms free. Every site starts from the same pristine geometry. Releasing
the grains permits relative sliding, so a constrained profile is a
different comparison. Site 31 defines a finite-cell reference, with no
assumption that its energy equals the dilute bulk value.

For a fully mobile, three-dimensionally periodic EAM substitution, the
guarded fixed-cell L-BFGS stage reserves one third of `max_iters` for
recovery. If necessary, a Cartesian L-BFGS-B restart uses
$\nabla_{\mathbf r}E=-\mathbf F$ and leaves a quarter of the remaining
steps for [isolated cutoff checks](../interface/README.md#relaxation-at-an-eam-cutoff).
If a trial violates the geometry guard, the native line search retries
with shorter steps from the last accepted iterate.
All stages share one budget per site. The default force test uses the
largest Euclidean atomic force in eV/Å. A contact requires inward forces
on opposite sides, continuous energy and a tangential residual within
`force_tol`. Geometry and force checks remain active. Vacancy, binding,
pinned and open geometries keep the original fixed-cell protocol.

Inspect `rows[].relaxation` and `controls.reference_relaxation` when
present. A `cutoff_stationary` entry preserves the raw force, the
tangential residual and the ordinary `force_converged` flag. A reference
can carry this information even when absent from `defect_sites`. A cutoff
minimum is specific to the table used. Compare other initial registries
and check reference sites before interpreting a physical preference.

## Outputs and limits

- `*_segregation.json` stores reference terms, individual site energies and
  per-layer counts, minima, arithmetic means and maxima over sampled sites.
  No symmetry weighting or thermal occupation is inferred.
- `*_segregation_report.txt` lists the sites. `*_segregation/` holds final
  ExtXYZ configurations. Surviving atoms keep input order after removal.
- `*_segregation.pdf` and optional `*_binding.pdf` use the
  [shared plot configuration](../io/PLOT_CONFIG.md).
- Invalid sites, nonfinite outputs and failed relaxations stop the scan.
  Use a fresh prefix to distinguish partial files from earlier results.

These are neutral, zero-temperature energy differences. Test lateral size,
slab thickness, reference-layer convergence, constraints and potential
suitability before quantitative use. See [LAMMPS results and open
issues](../../benchmark/segregation/README.md).

### Ideal competitive site occupancy

`canvas.segregation.occupancy.equilibrium([90,10], [[0.,0.],[.2,-.1]], 600., totals=[5.,2.])`
partitions two solutes between bulk and interface. Rows are site classes,
columns are species. Use positive binding for attractive sites in eV.
Pass `mu_ev` instead of `totals` for reservoir equilibrium. Each site can
accept at most one atom. Neglected interaction effects may require MC.
