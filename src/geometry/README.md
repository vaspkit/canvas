# Bundled structure implementation

This private CANVAS namespace contains the PyStrukit modules used by the
public Structure interface, pinned to Atomkit Web commit
`ba31a4bc5a335a0fa58688092ddd793930945bbb`. Source package references were
relocated from `backend.core` to `canvas.geometry`.
The upstream checkout is used only for cross-validation.

Keep the scientific implementations synchronized with the pinned source when
updating this snapshot. Include the structure model, its import closure, and
the registry owners for supercell construction, slab creation, strain,
transformations, vacuum, orthogonalization, and adsorbate placement.
Optional readers and external services retain their own dependency requirements.

Use `from canvas import Structure` for the public API. The default backend
runs locally without PyStrukit. The earlier private namespace remains
available for imports and unpickling. Explicit external conversion still
requires the target package.

The snapshot includes local changes to the density volume guard, ORCA atom
counts and adsorption boundary flags. CANVAS uses the signed torsion
convention of its setter. Against the pinned revision the Si/Ge parity fixture
gives 3.0413019121733753 versus 0 g/cm³ and +115.99770755517103 versus
−115.99770755517103 degrees. Both differences predate relocation.

## Native structure interchange

![Coordinate handling — Interpret fractional or Cartesian input and preserve site order and periodicity.](figures/geometry.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The bundled reader converts positions into a common cell convention before optional modeling and export.
    A["Read the input format with the bundled backend"] --> B{"Coordinate convention"}
    B -->|Fractional| C["Map positions with the row lattice"]
    B -->|Cartesian| D["Convert lengths to angstroms"]
    C --> E["Preserve site order, periodic axes and supported fields"]
    D --> E
    E --> F{"Requested operation"}
    F -->|Change basis| G["Transform lattice and fractional coordinates together"]
    F -->|Build structure| H["Construct the supercell, slab or adsorbate geometry"]
    F -->|Convert only| I["Write the target format"]
    G --> I
    H --> I
    I --> J["Check cell, sites and retained fields after reading back"]
```

</details>

CANVAS uses row cells in angstrom. Fractional positions satisfy
`r = f @ H`. For a change of basis `H' = U @ H` with unimodular integer
matrix U, `f' = f @ inverse(U)`. The frame converter keeps PBC as three
flags, velocities in angstrom/fs at the structure boundary and stress in
eV/angstrom cubed. For VASP the tensile stress is minus the kbar tensor
divided by 1602.1766208.

Use `Structure.from_file(path, format="xsf", backend="bundled")` and
`structure.to_file(path, format="traj", backend="bundled")` on the public
class. The private conversion name `to_ase` returns a CANVAS frame.
The format identifiers `ase-json` and `ase-traj` describe files.
The ULM reader supports numeric arrays and fixed-axis constraints.
An explicitly exported ASE or GPAW Python script needs its target program
when run separately. No target program is imported to write the script.

Adsorbates accept elements, explicit structures and starting geometries for
H2, O2, N2, CO, NO, OH, HCl, HF, H2O, CO2, NH3 and CH4. Supply an explicit
structure to reproduce a particular bond geometry or another molecule.
Solver readers cover explicit tables. They do not guarantee recovery of
every solver-specific property, symmetry setting or historical variant.
See focused validation (local archive `benchmark/noase/README.md`).
 
## Check installed operations

Run `python examples/geometry_inventory/check.py > inventory.json` from the
project root. For an installed package, use the following Python call anywhere.

```python
from canvas.geometry.operations.inventory import operation_inventory

report = operation_inventory(probe=True)
print(report["operations"]["builder.create_supercell"])
```

Without `probe=True` this is file discovery only, like `is_available`.
Pass `external_root` pointing to a PyStrukit package directory to distinguish
matching external files from declarations. External files are never executed
or substituted for bundled implementations. A missing owner gives its path.
Check the indicated package for a missing dependency and rerun the probe.

The probe uses a constructed simple cubic Al cell (3 Å), a layer (12 Å cell),
and an H guest. These are interface fixtures. A pass covers that case only.
Checks include indexed properties, speeds, constraints, periodicity,
stoichiometry and numeric helper results. To repeat specific checks, pass
`operations=["builder.create_supercell", "models.find_adsorption_sites"]`.
These internal checks do not register calculations or test external packages.

The CANVAS snapshot propagates explicit periodic axes on the tested
layer cuts, adsorption configurations, stacks and supercells. A vacuum
gap alone does not change a periodic axis. Stacks use the shared periodic
axes. Integer matrix supercells preserve open-coordinate offsets and
remap axes when the periodic subspace is representable.

The legacy `builder.create_supercell` and `builder.redefine_cell`
operations reset `fixed_atoms` and the selection mask. Both report
`limited` in the inventory. For a replicated cell with those fields
preserved use `StructureBuilder.apply_transformation(source, matrix)`
from `canvas.geometry.modeling.api.builder`. Use positive diagonal
replication factors for partially periodic inputs on this path.

### Fixed parent lattices

`canvas.geometry.alloy.map_parent(parent, relaxed, tolerance_a=.2)`
matches sites by minimum-image distance after homogeneous strain removal.
Use `pair_sqs(parent, ["Cu","Au"], 2, orbits, seed=2, steps=20)` on a
four-site cell with `orbits=[[[0,1],[1,2],[2,3],[3,0]]]` for a ring.
The count specifies the second species. The finite swap budget may leave
a nonzero mismatch. `screw_seed(parent, [2,2], 2.)` applies an isolated
screw displacement in Å to a z-periodic cylinder with open x and y.

### Probe grids

`canvas.geometry.porosity.probe_network(structure, radii_a, probe_a=1., shape=[24,24,24])`
traces six-connected free voxels in a periodic cell. Supply atomic exclusion
radii and a probe radius in Å. `through_fraction` counts free components
winding around the periodic cell, including no isolated cavities. Surface
area is estimated from voxel faces and has orientation bias.
Refine the grid and probe size independently.
