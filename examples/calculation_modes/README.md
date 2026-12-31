# Runnable calculation-mode snapshots

The [three-phonon control](anharmonic_rta/README.md) uses three repeats to
resolve opposite periodic images. The [SSCHA control](sscha_converged-ifc3/README.md)
uses two repeats to test an inversion-null response. The paired
r6 evidence (local archive `benchmark/scenarios/r6/README.md`) gives their recorded
inputs. The historical comparison manifest below describes the earlier
snapshots, including the earlier anharmonic input.

Each case directory carries the JSON input and its local structure or
force-constant files from a recorded public invocation. From a case directory,
run canvas --run task.json. Keep the checkout layout. For inference,
follow the [model instructions](../README.md#model-prerequisites) and place
the verified MACE-MH-1 weights in the repository-level `models/` directory.
The small training fixture remains in `calculation_modes/models/`.

The comparison manifest (local archive `benchmark/documentation/tutorials/mode-runs/mode-comparisons.json`)
pairs the JSON and INI results on the same settings and records which
observables were checked. The [manual chapter](../../manual/tutorials/mode_replays.md)
explains the settings and outputs. The short Monte Carlo, molecular dynamics
and coexistence jobs demonstrate the workflows and their diagnostics.
