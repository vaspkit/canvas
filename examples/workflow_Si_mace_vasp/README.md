# Silicon with MACE and VASP

Use this directory as the working directory. Provide a licensed `vasp_std`,
a Si PAW-PBE `POTCAR` and `mace-mh-1.model` with the `omat_pbe` head.
Load the VASP runtime environment. The tested WSL2 shell used
`ulimit -s unlimited`. Keep `KPOINTS.supercell` separate from `KPOINTS`.

~~~sh
canvas --run workflow.json
canvas --run search.json
canvas --run properties.json
~~~

These are independent workflows. Use `--validate-only` to inspect inputs
or `--resume` to recover an interrupted graph. Read `outputs.json` and
`workflow_state.json` in each output directory.

1. `workflow.json` relaxes the two-atom cell with MACE and uses the resulting
   structure for one electronic calculation in `static_results`.
2. `search.json` generates Si candidates with Crystor. `screen.json` relaxes
   candidates with MACE. The filter sends two distinct candidates to
   `refine.json`. Both the static check and variable-cell minimization receive
   the same screened structure. The last filter ranks converged VASP outputs.
   In `search_results` the fixed-geometry VASP ranking already reverses the
   MACE order. After relaxation the VASP separation is 139.05 meV/atom.
   Compare energy differences within each method. Two candidates and a
   coarse mesh cannot establish the ground state of silicon.
3. `properties.json` starts from the supplied diamond-type Si structure.
   MACE removes the initial atomic distortion. CANVAS then relaxes the cell
   with VASP and passes `@dft.structure` to the parallel EOS and phonon nodes
   in `properties_results`. The latter uses a standardized primitive cell
   and its own 16-atom sampling mesh. This example is independent of the
   candidate ranking experiment.
