# GaAs bulk properties through MCP

Use this example to check the transfer of a relaxed zinc-blende GaAs
primitive cell into static, harmonic and quasi-harmonic calculations.
The starting cell contains one Ga and one As atom and corresponds to a
conventional cubic lattice parameter of 5.65 Å.

## Workflow

| Node | Calculation |
| --- | --- |
| `relax` | Symmetry-preserving variable-cell relaxation at 0 GPa with a force tolerance of 1e-4 eV/Å and a stress tolerance of 1e-3 GPa. |
| `eos` | Third-order Birch–Murnaghan fit to seven energy–volume points within ±4% of the relaxed volume. The fractional coordinates stay fixed during isotropic strain. |
| `soec` | Static Cauchy stress–strain fit at strains up to ±0.6%, with the internal coordinates relaxed at each strain. |
| `phonon` | Central finite displacements of 0.01 Å, a 3 × 3 × 3 primitive supercell and a 4 × 4 × 4 DOS mesh. |
| `qha` | Independent IFC2 extraction at five volumes within ±4% of the relaxed volume. The same supercell and DOS mesh are used. Gibbs free energies at 0 GPa are minimized for 0, 100, 200 and 300 K. |

EOS, SOEC and phonon consume `@relax.structure`. QHA consumes that same
structure and starts only when `phonon_result.is_dynamically_stable` is
true. At each QHA volume the calculation independently checks phonon
stability. The workflow retains results from completed independent
branches when a later branch is blocked.

## Run and compare

Use a CANVAS environment with the Python MCP SDK and an existing trusted
MACE-MH-1 checkpoint. The recipe selects the `omat_pbe` head, CPU and
float64. From the repository root, choose a fresh output directory.

```sh
python benchmark/mcp_enhancement/verify_c5_gaas.py \
  --model /path/to/mace-mh-1.model \
  --output benchmark/mcp_enhancement/gaas-rerun
```

The verifier runs the five-node workflow over MCP stdio and submits each
task independently through the same SDK. Standalone relaxation starts
from the original POSCAR. The other standalone tasks read an exported
copy of the workflow-relaxed structure. The verifier compares the typed
workflow outputs with the checksummed numerical MCP receipts and writes
`properties.json` with the largest observed differences. Use
`--compare-existing --output <directory>` to repeat the comparison from
saved outputs. The complex JSON workflow is also executable with
`canvas --run workflow.json` from a staged directory containing the input
POSCAR and a local checkpoint named `mace-mh-1.model`.

See the C5 acceptance report (local archive `benchmark/mcp_enhancement/C5-GaAs.md`)
for the retained numerical data, figures and reference comparisons. The
reference run used MCP SDK 1.23.3. It executed the workflow JSON and
standalone requests through MCP, with separate CLI preflight coverage.

## Scope

The supercell, DOS mesh and temperature grid are sized for integration
acceptance. Production predictions require convergence checks of those
settings and of the EOS and QHA volume grids. The model energy uses its
native reference and the QHA heat capacities use one mole of two-atom
primitive cells. This recipe uses harmonic force constants without an
explicit non-analytical dipole correction. The experiment comparison
and the numerical workflow comparison serve different purposes.
