# Enhanced sampling examples

Copy [well_tempered](well_tempered/) to an empty directory and run
`canvas --run task.in` with CANVAS installed. Leave POSCAR in that directory.
The example uses built-in shifted Lennard-Jones interactions. Check
`sample_HILLS` for six deposits, `sample_atomistic.json` for CV history and
`sample_pmf.pdf` for a provisional estimate. Set `bias_factor` above one.
Use `canvas --run task.json` for the same input in JSON.

| Folder | Calculation | Quantity to inspect |
|---|---|---|
| [collective](collective/) | Ar cluster, torsion plus smooth contacts | cv, bias_ev, bias_forces_ev_a |
| [metadynamics](metadynamics/) | Fixed Gaussian height | sample_HILLS |
| [well_tempered](well_tempered/) | Damped Gaussian heights | bias_ev and hill heights |
| [abf](abf/) | Radial mean force | counts, mean_force_ev_a |
| [umbrella2d](umbrella2d/) | Four distance and angle windows | overlap_gap and pmf_ev |
| [fes](fes/) | Weighted two-well model | minima and barrier_from_global_ev |
| [fep](fep/) | One ensemble with two energy scales | delta_f_ev |
| [bar](bar/) | Forward and reverse work | delta_f_ev and fep_closure_ev |
| [mbar](mbar/) | Three energy scales | energies_ev, overlap, uncertainty |
| [uncertainty](uncertainty/) | Signed cycle and block bootstrap | closure_ev and interval_95_ev |

Each case is independent. The data-only workflows
`fes` and `uncertainty`, write `sample_free_energy.json`. All atomistic
examples write `sample_atomistic.json`. Both 2D examples generate separate
heat map and contour PDFs. CV angles are radians. Energies are eV per system.
These deliberately short runs demonstrate methods and input formats.
Check equilibration, sampling length, block size, independent seeds and
state overlap before drawing physical conclusions.

[Atomistic guide](../../src/atomistic/README.md) ·
[Estimators](../../src/free_energy/README.md) ·
Independent comparisons (local archive `benchmark/phase4b_20261213/README.md`)
