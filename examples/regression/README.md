# CANVAS scientific regression

Run from the checkout with CANVAS installed in editable mode. Use the same
interpreter for NumPy, SciPy, ASE, spglib and the LAMMPS Python package with
the MANYBODY styles. The default model directory is the installed LAMMPS
package's `share/lammps/potentials`. Supply `--models DIR` for another location.
The three required files are `Al_mm.eam.fs`, `Al_zhou.eam.alloy` and
`CuNi.eam.alloy`. Keep Python assertions enabled.

```sh
python examples/regression/run.py
python examples/regression/run.py --extended
python examples/regression/run.py --models /path/to/potentials --output /path/to/new-run
python examples/regression/interfaces.py /path/to/potentials /path/to/new-routes
python -m unittest discover -s examples/regression -p test_regression.py
```

Each run creates a new directory under `benchmark/regression` unless an explicit
unused path is supplied. Open README.md for paired measurements and links to
the case parameters, raw files and adaptive events. The CSV stores unrounded
values. The environment file records the interpreter, source hashes, model
hashes and package versions. Per-case folders contain input.json, run.json,
run.log and the native outputs. Use the task name to join CSV rows to folders.

```mermaid
flowchart TD
    A[Choose quick or extended cases] --> B[Check models and dependencies]
    B -->|Unavailable| C[SKIPPED]
    B -->|Ready| D[Run CANVAS and LAMMPS]
    D --> E{Converged?}
    E -->|No| F[NOT_CONVERGED]
    E -->|Yes| G[Compare paired measurements and path frames]
    G --> H[PASS or OUT_OF_TOLERANCE]
    D -->|Exception| I[ERROR with traceback]
    C --> J[Write reports and continue]
    F --> J
    H --> J
    I --> J
```

A task passes only if **all** its rows pass. The command returns 1 on any
missing reference, failure or discrepancy. The Cu/Ni restart report (local archive `benchmark/regression/cuni_refine/README.md`)
retains the earlier discrepancy and the revised comparison. A force rejection followed by a successful restart
is recorded separately from a failed accepted path.

## Physical definitions and absolute limits

- **Elasticity.** Four-atom FCC Al at 4.04525979341707 Å with Mendelev EAM/FS.
  Apply uniaxial engineering strain at fixed fractional positions. For each
  maximum strain h in 0.001, 0.0005, 0.00016, 0.00008, 0.00004 and 0.00002,
  use x = −h, −h/2, 0, h/2, h. Compare the CANVAS stress fit with the LAMMPS
  slope Σxσxx/Σx² using σxx = −0.0001 pxx in GPa for pressure in bar.
  Compare the separate energy estimates
  160.2176634 [E(h) + E(−h) − 2E(0)] / (V₀ h²) in GPa.
  Limits are 0.001 GPa for stress and 0.01 GPa for curvature.
  The historical three-decimal stress values have a 0.00051 GPa limit.
  Finite-strain estimates can differ between methods.
- **Vacancy and surface.** Use Zhou Al at 4.0816549 Å, with bulk chemical
  potential μ = Ebulk/4. A single vacancy leaves N = 4n³ − 1 atoms and
  formation energy Edef − Nμ. A symmetric (001) slab has two faces of area A
  and γ = 16.02176634 (Eslab − Nμ)/(2A) in J/m². Compare static and
  independently relaxed fixed cells. Quick uses n = 2 and eight layers.
  Extended adds n = 3, 4 and 12, 16 layers. Check counts exactly, area within
  1e−8 Å², reference within 1e−7 eV, total energy within 1e−5 eV and excess
  within 2e−5 in its reported units. Relaxed forces must reach 1e−4 eV/Å.
- **Opening paths.** Cu(001), Ni(001) and Cu/Ni use adaptive loading from
  0 to 8 Å. Quick uses an initial 1 Å increment and one mobile plane per side.
  Extended adds 0.5 and 0.1 Å with one plane and 1 Å with five planes.
  LAMMPS independently minimizes on the CANVAS accepted displacement grid
  and re-evaluates saved snapshots. The grid is shared. The peak is the largest
  sampled tensile traction. Work is 16.02176634 (Elower + Eupper − E₀)/A
  in J/m². Report the requested and observed split separately when available.
  Require an interior peak and separated final fragments. Compare traction
  within 0.01 GPa, gaps within 0.001 Å, energies within 1e−5 eV and work
  within 1e−5 J/m². See the comparison JSON for every limit and the
  [fracture protocol](../fracture/README.md) for the constraints.

## Entry points

The separate interface check requires the installed `canvas` executable
beside the Python interpreter and an environment accepted by the MCP server.
It runs one physical example per module via Python, INI, JSON, direct CLI
flags and MCP stdio. It compares SHA-256 hashes of the stiffness tensor file
or the primary defect, surface or fracture JSON against the Python result.
Model copies are removed after each call. This checks delivery of identical
inputs, independently of the scientific comparisons above.

See the recorded results (local archive `benchmark/regression/README.md`).

## Cu/Ni adhesion and Cu Σ5 segregation

These two focused checks run separately from the general suite. Use a new
output directory per run and a local copy of `CuNi.eam.alloy`. Run from
the repository root with the installed `canvas` CLI and Python API.

```bash
model="$LAMMPS_ROOT/share/lammps/potentials/CuNi.eam.alloy"
python examples/regression/contact_routes.py "$model" run/routes interface
python examples/regression/contact_routes.py "$model" run/routes segregation
python examples/regression/contact_routes.py "$model" run/one_step interface --one-step
python examples/regression/contact_routes.py "$model" run/one_step segregation --one-step
```

Each task writes `routes.json` under its task directory. The regular check
requires identical primary JSON across the five entry points. With
`--one-step` each route must report an exhausted budget and leave no primary
result. The paired calculations (local archive `benchmark/interface_segregation_20261212/README.md`)
describe how to run the independent relaxations and then use
[contact_singlepoints.py](contact_singlepoints.py) to verify saved structures.
The single-point check requires LAMMPS in the same Python environment.
