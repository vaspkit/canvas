# Tutorial calculation inputs

Copy the desired subdirectory into a fresh working directory and keep PLOT.json
and initial.POSCAR beside task.json. Start with `canvas --run task.json --validate-only`.
Run `canvas --run task.json` only when the calculation is budgeted.

| Directory | Purpose | Check |
|---|---|---|
| [eos_Ar](eos_Ar/) | Compare energy–volume fits | Interior minimum and positive modulus |
| [qha_Ar](qha_Ar/) | Explore thermal expansion and pressure | Equilibrium volume inside the sampled interval |
| [coexistence_Ar](coexistence_Ar/) | Follow two phases using MD | Stationary replicas before estimating a melting point |

Use separate output directories for each variant. See the manual (external reference `manual/index.md`)
for the scientific context and the [example catalog](../README.md) for other systems.
